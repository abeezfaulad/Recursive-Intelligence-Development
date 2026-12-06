"""Sample-based evaluation primitives for RID."""
from __future__ import annotations
import math, statistics
from dataclasses import dataclass
from typing import Sequence

def _samples(values: Sequence[float], name: str) -> tuple[float, ...]:
    data = tuple(float(v) for v in values)
    if len(data) < 2 or any(not math.isfinite(v) for v in data):
        raise ValueError(f"{name} must contain at least two finite observations")
    return data

def _se(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0

@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    description: str
    cost: float = 0.0
    payload: str = ""
    def __post_init__(self):
        if not self.candidate_id.strip(): raise ValueError("candidate_id cannot be empty")
        if not math.isfinite(self.cost) or self.cost < 0: raise ValueError("cost must be finite and non-negative")

@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: Candidate
    observations: int
    mean_future_gain: float
    future_gain_se: float
    future_gain_lcb: float
    mean_old_task_damage: float
    old_task_damage_se: float
    old_task_damage_ucb: float
    conservative_net_gain: float
    accepted: bool
    reasons: tuple[str, ...]

def evaluate_candidate(candidate: Candidate, future_gain_samples: Sequence[float],
                       old_task_damage_samples: Sequence[float], *,
                       retention_weight: float = 1.0, retention_budget: float = math.inf,
                       confidence_z: float = 1.645) -> CandidateEvaluation:
    """Normal-approximation confidence bounds; not distribution-free guarantees."""
    gains, damage = _samples(future_gain_samples, "future gains"), _samples(old_task_damage_samples, "old-task damages")
    if len(gains) != len(damage): raise ValueError("future gains and old-task damages must be paired")
    if not math.isfinite(retention_weight) or retention_weight < 0: raise ValueError("invalid retention_weight")
    if math.isnan(retention_budget) or retention_budget < 0: raise ValueError("invalid retention_budget")
    if not math.isfinite(confidence_z) or confidence_z < 0: raise ValueError("invalid confidence_z")
    gm, dm = statistics.fmean(gains), statistics.fmean(damage)
    gs, ds = _se(gains), _se(damage)
    gl, du = gm-confidence_z*gs, dm+confidence_z*ds
    net = gl-retention_weight*du-candidate.cost
    reasons=[]
    if gl <= 0: reasons.append("future_gain_not_confidently_positive")
    if du > retention_budget: reasons.append("retention_budget_exceeded")
    if net <= 0: reasons.append("conservative_net_gain_not_positive")
    return CandidateEvaluation(candidate,len(gains),gm,gs,gl,dm,ds,du,net,not reasons,tuple(reasons))
