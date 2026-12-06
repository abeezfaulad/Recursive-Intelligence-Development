"""ASSE: conservative candidate ranking."""
from rid.core.evaluation import CandidateEvaluation
def rank_candidates(evaluations):
    return sorted(evaluations,key=lambda x:(x.accepted,x.conservative_net_gain),reverse=True)
__all__=["rank_candidates"]
