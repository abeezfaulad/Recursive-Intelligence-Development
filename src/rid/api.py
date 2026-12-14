"""Stable, dependency-light public API for RID."""
from rid.asse import rank_candidates
from rid.ckee import ScenarioComparison, ScenarioOutcome, compare_scenarios
from rid.core import (
    FLISApproximation, FullFaceThirdDerivativeCertificate, FLISRegularityCertificate, FLISResult, FLISV2Error, MAX_INTERVENTIONS, compute_flis_v2,
    compute_flis_v2_json, flis_v2_error_envelope, serialize_flis_v2_error,
    approximate_flis_from_loss_derivatives,
    binary_logistic_affine_third_derivative_bound,
    append_retention_record, audit_flis_approximation, compute_flis,
    explain_candidate_evaluation, validate_retention_ledger,
    RetentionBudgetExceeded, sequential_hoeffding_bounds,
    sequential_empirical_bernstein_bounds,
)
from rid.core.evaluation import Candidate, CandidateEvaluation, evaluate_candidate
from rid.engine import RIDFramework, RIDRun
from rid.lkr import KnowledgeStoreProtocol, KnowledgeVersion, SQLiteKnowledgeStore, VersionedKnowledgeStore
from rid.pipeline import PipelineRun, RegisteredProposal, RIDPipeline
from rid.sdpe import Hypothesis, HypothesisRegistry
from rid.sfs import evaluate_candidate as evaluate_structural_candidate
from rid.structure import Relationship, RIDStructure, StructuralIntervention
from rid.structural_bridge import StructuralLearningBridge, compute_structural_flis
from rid.structural_model import RIDStructuralModel, propose_relationship_additions, structural_feature_dim
from rid.adapt import (
    RidgeFewShotRegressor, FewShotRegressionTask, FewShotRegressionEvaluation,
    evaluate_few_shot_regression, FewShotComparison, compare_few_shot_regression,
)
from rid.nn import (
    BackendCapabilities, LayerState, ModelBackend, ModelState, ParameterTensor, RIDModel, RIDTorchModel, available_backends,
    StateIntervention, StateLossEvaluator, compute_state_flis,
    create_model, get_backend, register_backend,
)

__all__ = [
    "BackendCapabilities", "LayerState", "ModelState", "ParameterTensor", "Candidate", "CandidateEvaluation",
    "FLISApproximation", "FullFaceThirdDerivativeCertificate", "FLISRegularityCertificate", "FLISResult", "FLISV2Error", "MAX_INTERVENTIONS", "ModelBackend",
    "RetentionBudgetExceeded", "Hypothesis", "HypothesisRegistry", "RIDTorchModel",
    "KnowledgeStoreProtocol", "KnowledgeVersion", "PipelineRun", "RIDFramework", "RIDModel",
    "RIDPipeline", "RIDRun", "RegisteredProposal", "SQLiteKnowledgeStore",
    "ScenarioComparison", "ScenarioOutcome", "VersionedKnowledgeStore",
    "append_retention_record", "approximate_flis_from_loss_derivatives", "binary_logistic_affine_third_derivative_bound",
    "audit_flis_approximation", "available_backends", "compare_scenarios",
    "compute_flis", "compute_flis_v2", "compute_flis_v2_json",
    "flis_v2_error_envelope", "serialize_flis_v2_error", "create_model", "evaluate_candidate",
    "evaluate_structural_candidate", "explain_candidate_evaluation",
    "get_backend", "rank_candidates", "register_backend",
    "sequential_hoeffding_bounds", "sequential_empirical_bernstein_bounds",
    "validate_retention_ledger", "StateIntervention", "StateLossEvaluator", "compute_state_flis",
    "Relationship", "RIDStructure", "StructuralIntervention", "StructuralLearningBridge",
    "compute_structural_flis", "RIDStructuralModel", "propose_relationship_additions",
    "structural_feature_dim", "RidgeFewShotRegressor", "FewShotRegressionTask",
    "FewShotRegressionEvaluation", "evaluate_few_shot_regression",
    "FewShotComparison", "compare_few_shot_regression",
]