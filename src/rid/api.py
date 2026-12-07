"""Stable, dependency-light public API for RID.

Optional graph-learning dependencies are deliberately not imported here.
"""
from rid.asse import rank_candidates
from rid.ckee import ScenarioComparison, ScenarioOutcome, compare_scenarios
from rid.core import (
    FLISApproximation,
    FLISResult,
    approximate_flis_from_loss_derivatives,
    append_retention_record,
    audit_flis_approximation,
    compute_flis,
    explain_candidate_evaluation,
    validate_retention_ledger,
    RetentionBudgetExceeded,
    sequential_hoeffding_bounds,
)
from rid.core.evaluation import Candidate, CandidateEvaluation, evaluate_candidate
from rid.engine import RIDFramework, RIDRun
from rid.lkr import KnowledgeVersion, SQLiteKnowledgeStore, VersionedKnowledgeStore
from rid.pipeline import PipelineRun, RegisteredProposal, RIDPipeline
from rid.sdpe import Hypothesis, HypothesisRegistry
from rid.sfs import evaluate_candidate as evaluate_structural_candidate
from rid.structure import Relationship, RIDStructure, StructuralIntervention
from rid.structural_bridge import StructuralLearningBridge, compute_structural_flis
from rid.structural_model import (
    RIDStructuralModel,
    propose_relationship_additions,
    structural_feature_dim,
)

__all__ = [
    "Candidate", "CandidateEvaluation", "FLISApproximation", "FLISResult",
    "approximate_flis_from_loss_derivatives", "append_retention_record",
    "audit_flis_approximation", "explain_candidate_evaluation",
    "validate_retention_ledger", "RetentionBudgetExceeded", "Hypothesis",
    "HypothesisRegistry", "KnowledgeVersion", "PipelineRun", "RIDFramework",
    "RIDPipeline", "RIDRun", "RegisteredProposal", "SQLiteKnowledgeStore",
    "ScenarioComparison", "ScenarioOutcome", "VersionedKnowledgeStore",
    "compare_scenarios", "compute_flis", "evaluate_candidate",
    "sequential_hoeffding_bounds", "evaluate_structural_candidate",
    "rank_candidates", "Relationship", "RIDStructure",
    "StructuralIntervention", "StructuralLearningBridge", "compute_structural_flis",
    "RIDStructuralModel", "propose_relationship_additions", "structural_feature_dim",
]
