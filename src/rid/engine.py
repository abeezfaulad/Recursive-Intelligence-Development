"""Integrated, evaluator-driven RID research loop."""
from dataclasses import dataclass
from statistics import NormalDist
from rid.asse.selection import rank_candidates
from rid.core.evaluation import Candidate,CandidateEvaluation,evaluate_candidate
from rid.lkr.store import VersionedKnowledgeStore
@dataclass(frozen=True)
class RIDRun:
    evaluations:tuple[CandidateEvaluation,...]
    selected:CandidateEvaluation|None
    committed_version:int|None
class RIDFramework:
    """Coordinates modules; caller supplies actual model/task evaluation samples."""
    def __init__(self,initial_state,*,retention_weight=1.0,retention_budget=0.1,confidence_z=1.645,familywise_alpha=0.05,knowledge_store=None):
        if not 0 < familywise_alpha < 1: raise ValueError("familywise_alpha must be between zero and one")
        self.knowledge=knowledge_store if knowledge_store is not None else VersionedKnowledgeStore(initial_state)
        self.retention_weight=retention_weight; self.retention_budget=retention_budget
        self.confidence_z=confidence_z; self.familywise_alpha=familywise_alpha
    def evaluate_and_apply(self,candidates,evaluator):
        if not candidates: return RIDRun((),None,None)
        # Bonferroni-adjust both one-sided bounds (future gain and retention damage)
        # across every candidate proposal.
        adjusted_z=NormalDist().inv_cdf(1-self.familywise_alpha/(2*len(candidates)))
        reports=[]
        for candidate in candidates:
            samples=evaluator(candidate)
            reports.append(evaluate_candidate(candidate,samples["future_gains"],samples["old_task_damages"],
                retention_weight=self.retention_weight,retention_budget=self.retention_budget,confidence_z=max(self.confidence_z,adjusted_z)))
        ranked=rank_candidates(reports)
        selected=next((x for x in ranked if x.accepted),None)
        version=None
        if selected:
            patch={"last_applied_candidate":selected.candidate.candidate_id}
            if selected.candidate.payload: patch["last_candidate_payload"]=selected.candidate.payload
            version=self.knowledge.apply(selected,patch).version
        return RIDRun(tuple(ranked),selected,version)
__all__=["RIDFramework","RIDRun"]
