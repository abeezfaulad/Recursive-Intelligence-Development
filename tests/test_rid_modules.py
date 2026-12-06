import pytest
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

def test_future_and_retention_samples_need_not_be_paired():
    result = evaluate_candidate(Candidate("a","x"),[.1,.2],[.1,.2,.3])
    assert result.future_observations == 2
    assert result.retention_observations == 3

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
