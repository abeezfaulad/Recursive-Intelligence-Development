import pytest


def _positive(_candidate):
    return {
        "future_gains": [0.8, 0.9, 0.85, 0.88],
        "old_task_damages": [0.0, 0.01, 0.0, 0.01],
    }


def _negative(_candidate):
    return {
        "future_gains": [-0.2, -0.1, -0.15, -0.12],
        "old_task_damages": [0.0, 0.01, 0.0, 0.01],
    }
from rid.core.evaluation import Candidate,evaluate_candidate
from rid.asse.selection import rank_candidates
from rid.lkr.store import VersionedKnowledgeStore
from rid.sdpe.registry import Hypothesis,HypothesisRegistry
from rid.ckee.comparison import ScenarioOutcome,compare_scenarios
from rid.engine import RIDFramework

def test_evaluation_accepts_good_candidate():
    r=evaluate_candidate(Candidate("a","good"),[.4,.5,.45],[.01,.02,.01],retention_budget=.1)
    assert r.accepted

def test_evaluation_rejects_retention_violation():
    r=evaluate_candidate(Candidate("a","bad"),[.5,.6],[.2,.3],retention_budget=.1)
    assert not r.accepted and "retention_budget_exceeded" in r.reasons

def test_future_and_retention_samples_may_have_different_counts():
    result = evaluate_candidate(
        Candidate("a", "x"),
        [1.0, 1.1],
        [0.0, 0.1, 0.0],
        retention_weight=0.0,
        retention_budget=1.0,
    )
    assert result.future_observations == 2
    assert result.old_task_damage_observations == 3
    assert result.observations == 2  # legacy alias for future observations

def test_asse_ranks_accepted_first():
    good=evaluate_candidate(Candidate("good","x"),[.5,.6],[0,0])
    bad=evaluate_candidate(Candidate("bad","x"),[-.5,-.6],[0,0])
    assert rank_candidates([bad,good])[0].candidate.candidate_id=="good"

def test_lkr_apply_and_rollback():
    store=VersionedKnowledgeStore({"nodes":2})
    report=evaluate_candidate(Candidate("a","x"),[.5,.6],[0,0])
    assert store.apply(report,{"nodes":3}).version==1
    assert store.rollback(0).state["nodes"]==2

def test_lkr_rejects_unsafe_commit():
    store=VersionedKnowledgeStore({})
    report=evaluate_candidate(Candidate("a","x"),[-.5,-.6],[0,0])
    with pytest.raises(ValueError,match="failed evaluation"): store.apply(report,{})

def test_sdpe_requires_evidence_and_explicit_review():
    reg=HypothesisRegistry(); reg.add(Hypothesis("h1","possible relation"))
    with pytest.raises(ValueError,match="without evidence"): reg.review("h1",accepted=True,note="reviewed")
    reg.attach_evidence("h1","dataset:trial")
    assert reg.review("h1",accepted=True,note="human reviewed").status=="supported"

def test_ckee_is_descriptive_not_causal():
    c=compare_scenarios(ScenarioOutcome("base","baseline",.2),ScenarioOutcome("alt","simulated",.4))
    assert c.utility_difference==pytest.approx(.2)
    assert "not a causal estimate" in c.interpretation

def test_full_engine_evaluates_ranks_and_commits():
    rid=RIDFramework({"items":3},retention_budget=.1)
    cs=[Candidate("good","good",payload="edge:a-b"),Candidate("bad","bad")]
    def evaluator(c):
        return {"future_gains":[.4,.5,.45],"old_task_damages":[.01,.02,.01]} if c.candidate_id=="good" else {"future_gains":[-.3,-.2,-.4],"old_task_damages":[0,0,0]}
    result=rid.evaluate_and_apply(cs,evaluator)
    assert result.selected.candidate.candidate_id=="good"
    assert result.committed_version==1
    assert rid.knowledge.current.state["last_applied_candidate"]=="good"

def test_engine_handles_empty_candidate_set():
    rid=RIDFramework({})
    result=rid.evaluate_and_apply([],lambda candidate: {})
    assert result.selected is None
    assert result.committed_version is None

def test_engine_validates_familywise_alpha():
    with pytest.raises(ValueError,match="familywise_alpha"):
        RIDFramework({},familywise_alpha=1.0)

def test_evaluation_rejects_single_observation_for_confidence_bounds():
    with pytest.raises(ValueError,match="at least two finite observations"):
        evaluate_candidate(Candidate("single","one sample"),[0.5],[0.0])

def test_engine_uses_joint_bonferroni_threshold(monkeypatch):
    from statistics import NormalDist
    import rid.engine as engine_module
    observed=[]
    original=engine_module.evaluate_candidate
    def capture(*args,**kwargs):
        observed.append(kwargs["confidence_z"])
        return original(*args,**kwargs)
    monkeypatch.setattr(engine_module,"evaluate_candidate",capture)
    rid=RIDFramework({},familywise_alpha=0.05)
    candidates=[Candidate("a","a"),Candidate("b","b")]
    rid.evaluate_and_apply(candidates,lambda _: {
        "future_gains":[0.5,0.6],"old_task_damages":[0.0,0.0]
    })
    expected=NormalDist().inv_cdf(1-0.05/(2*len(candidates)))
    assert observed == pytest.approx([expected,expected])


def test_sdpe_registry_defensively_copies_hypotheses():
    registry = HypothesisRegistry()
    source = Hypothesis("copy-safe", "candidate relation")
    registry.add(source)
    source.status = "supported"
    source.evidence_refs.append("unreviewed")
    exposed = registry.list()[0]
    exposed.status = "supported"
    exposed.evidence_refs.append("mutated")
    stored = registry.list()[0]
    assert stored.status == "proposed"
    assert stored.evidence_refs == []


def test_sdpe_rejects_preapproved_hypotheses_and_empty_review_notes():
    registry = HypothesisRegistry()
    with pytest.raises(ValueError, match="proposed status"):
        registry.add(Hypothesis("preapproved", "claim", status="supported"))
    registry.add(Hypothesis("review-note", "claim"))
    registry.attach_evidence("review-note", "evidence:1")
    with pytest.raises(ValueError, match="review note"):
        registry.review("review-note", accepted=True, note="  ")


def test_ckee_preserves_observed_vs_simulated_provenance():
    result = compare_scenarios(
        ScenarioOutcome("observed", "measured baseline", 0.2, is_observed=True),
        ScenarioOutcome("simulated", "counterfactual", 0.5, is_observed=False),
    )
    assert result.baseline_is_observed is True
    assert result.alternative_is_observed is False
    assert "mixed observed/simulated" in result.interpretation
    assert "not a causal estimate" in result.interpretation



def test_validated_commit_transform_applies_real_graph_intervention_atomically():
    from rid.benchmarks.structural_intervention import (
        Relationship, RelationshipOperation, StructuralGraph,
        StructuralIntervention, apply_intervention,
    )

    initial = {
        "graph": {
            "nodes": ["a", "b", "c"],
            "relationships": [
                {"source": "a", "target": "b", "relation": "bond", "weight": 1.0}
            ],
        }
    }
    calls = []

    def execute(candidate, state):
        calls.append(candidate.candidate_id)
        graph_data = state["graph"]
        graph = StructuralGraph(
            tuple(graph_data["nodes"]),
            tuple(Relationship(**edge) for edge in graph_data["relationships"]),
        )
        intervention = StructuralIntervention(
            candidate.candidate_id,
            (RelationshipOperation(
                "add-bc", "add", Relationship("b", "c", "bond", 0.5)
            ),),
        )
        result = apply_intervention(graph, intervention)
        return {
            "graph": {
                "nodes": list(result.graph.nodes),
                "relationships": [
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "relation": edge.relation,
                        "weight": edge.weight,
                    }
                    for edge in result.graph.relationships
                ],
            },
            "last_intervention_audit": {
                "candidate_id": result.candidate_id,
                "before_sha256": result.before_hash,
                "after_sha256": result.after_hash,
                "intervention_sha256": result.intervention_hash,
            },
        }

    framework = RIDFramework(initial, candidate_commit_transform=execute)
    candidate = Candidate("add-bc", "add a structural relationship")
    result = framework.evaluate_and_apply_validated(
        [candidate], _positive, _positive
    )
    assert result.selected is not None
    assert result.committed_version == 1
    assert calls == ["add-bc"]
    committed = framework.knowledge.current.state
    assert len(committed["graph"]["relationships"]) == 2
    assert committed["last_intervention_audit"]["candidate_id"] == "add-bc"
    assert committed["last_intervention_audit"]["before_sha256"] != committed["last_intervention_audit"]["after_sha256"]
    assert initial["graph"]["relationships"] == [
        {"source": "a", "target": "b", "relation": "bond", "weight": 1.0}
    ]


def test_candidate_commit_transform_is_not_called_when_validation_rejects():
    calls = []
    framework = RIDFramework(
        {"graph": {"nodes": ["a"], "relationships": []}},
        candidate_commit_transform=lambda candidate, state: calls.append(candidate),
    )
    result = framework.evaluate_and_apply_validated(
        [Candidate("rejected", "reject me")], _positive, _negative
    )
    assert result.selected is None
    assert result.committed_version is None
    assert calls == []
    assert framework.knowledge.current.version == 0


def test_candidate_commit_transform_cannot_mutate_store_or_reserved_metadata():
    initial = {"graph": {"nodes": ["a"], "relationships": []}}

    def transform(candidate, state):
        state["graph"]["nodes"].append("local-only")
        return {"extra": "safe"}

    framework = RIDFramework(initial, candidate_commit_transform=transform)
    result = framework.evaluate_and_apply(
        [Candidate("copy", "copy state")], _positive
    )
    assert result.committed_version == 1
    assert framework.knowledge.current.state["graph"]["nodes"] == ["a"]
    assert initial["graph"]["nodes"] == ["a"]

    bad = RIDFramework(
        {"graph": {"nodes": ["a"]}},
        candidate_commit_transform=lambda candidate, state: {
            "last_applied_candidate": "spoofed"
        },
    )
    with pytest.raises(ValueError, match="reserved commit keys"):
        bad.evaluate_and_apply([Candidate("reserved", "reserved")], _positive)
    assert bad.knowledge.current.version == 0


def test_candidate_commit_transform_must_return_mapping_and_failure_rolls_back():
    framework = RIDFramework(
        {"graph": {"nodes": ["a"]}},
        candidate_commit_transform=lambda candidate, state: ["not", "a", "mapping"],
    )
    with pytest.raises(TypeError, match="return a mapping"):
        framework.evaluate_and_apply([Candidate("bad-result", "bad")], _positive)
    assert framework.knowledge.current.version == 0



def test_candidate_commit_transform_accepts_readonly_mappings_and_rejects_non_string_keys():
    from types import MappingProxyType

    readonly = RIDFramework(
        {"graph": {"nodes": ["a"]}},
        candidate_commit_transform=lambda candidate, state: MappingProxyType(
            {"graph_revision": "r2"}
        ),
    )
    result = readonly.evaluate_and_apply([Candidate("readonly", "readonly")], _positive)
    assert result.committed_version == 1
    assert readonly.knowledge.current.state["graph_revision"] == "r2"

    invalid = RIDFramework(
        {"graph": {"nodes": ["a"]}},
        candidate_commit_transform=lambda candidate, state: {1: "invalid"},
    )
    with pytest.raises(ValueError, match="keys must be strings"):
        invalid.evaluate_and_apply([Candidate("bad-key", "bad key")], _positive)
    assert invalid.knowledge.current.version == 0



def test_rid_engine_can_commit_builtin_structural_graph_intervention():
    import json
    from rid.benchmarks.structural_intervention import structural_graph_commit_transform

    initial = {
        "graph": {
            "nodes": ["a", "b"],
            "relationships": [
                {"source": "a", "target": "b", "relation": "bond", "weight": 1.0}
            ],
        }
    }
    candidate = Candidate(
        "add-reverse", "add reverse relationship",
        payload=json.dumps({"operations": [
            {"operation_id": "add", "action": "add", "source": "b",
             "target": "a", "relation": "bond", "weight": 1.0}
        ]}),
    )
    framework = RIDFramework(
        initial, candidate_commit_transform=structural_graph_commit_transform()
    )
    result = framework.evaluate_and_apply_validated(
        [candidate], _positive, _positive
    )
    assert result.committed_version == 1
    committed = framework.knowledge.current.state
    assert len(committed["graph"]["relationships"]) == 2
    assert committed["last_structural_intervention"]["added_relationships"] == 1
    assert len(initial["graph"]["relationships"]) == 1
    restored = framework.knowledge.rollback(0)
    assert restored.state == initial



def test_invalid_structural_candidate_aborts_engine_commit_without_state_change():
    import json
    from rid.benchmarks.structural_intervention import structural_graph_commit_transform

    initial = {
        "graph": {
            "nodes": ["a", "b"],
            "relationships": [],
        }
    }
    candidate = Candidate(
        "invalid-endpoint", "reference an unknown node",
        payload=json.dumps({"operations": [
            {"operation_id": "add", "action": "add", "source": "a",
             "target": "missing", "relation": "bond"}
        ]}),
    )
    framework = RIDFramework(
        initial, candidate_commit_transform=structural_graph_commit_transform()
    )
    with pytest.raises(ValueError, match="endpoints must exist"):
        framework.evaluate_and_apply([candidate], _positive)
    assert framework.knowledge.current.version == 0
    assert framework.knowledge.current.state == initial



def test_hoeffding_bounds_use_each_outcome_vectors_own_sample_count():
    import math

    result = evaluate_candidate(
        Candidate("unequal-hoeffding", "different partition sizes"),
        [0.8, 0.9],
        [0.0, 0.1, 0.2],
        confidence_method="hoeffding",
        confidence_alpha=0.05,
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 1.0),
        retention_weight=0.0,
        retention_budget=1.0,
    )
    future_radius = math.sqrt(math.log(1 / 0.05) / (2 * 2))
    damage_radius = math.sqrt(math.log(1 / 0.05) / (2 * 3))
    assert result.future_gain_lcb == pytest.approx(0.85 - future_radius)
    assert result.old_task_damage_ucb == pytest.approx(0.1 + damage_radius)
    assert result.future_observations == 2
    assert result.old_task_damage_observations == 3



def test_candidate_commit_transform_cannot_overwrite_cumulative_retention_ledger():
    framework = RIDFramework(
        {"graph": {"nodes": ["a"]}},
        candidate_commit_transform=lambda candidate, state: {
            "_rid_cumulative_retention_ledger": {"forged": True}
        },
    )
    with pytest.raises(ValueError, match="retention ledger"):
        framework.evaluate_and_apply([Candidate("ledger", "ledger")], _positive)
    assert framework.knowledge.current.version == 0
