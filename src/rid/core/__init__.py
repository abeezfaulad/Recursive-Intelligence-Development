"""Core FLIS, evaluation, audit, and retention APIs."""
from .decision_audit import audit_flis_approximation, explain_candidate_evaluation
from .evaluation import Candidate, CandidateEvaluation, evaluate_candidate
from .flis import FLISResult, compute_flis
from .flis_approx import FLISApproximation, approximate_flis_from_loss_derivatives
from .smooth_hessian import SmoothHessianEstimate, estimate_gaussian_smoothed_hessian
from .sequential import sequential_empirical_bernstein_bounds, sequential_hoeffding_bounds
from .retention import (
    LEDGER_KEY,
    RetentionBudgetExceeded,
    append_retention_record,
    validate_retention_ledger,
)

__all__ = [
    "Candidate", "CandidateEvaluation", "FLISApproximation", "FLISResult",
    "LEDGER_KEY", "RetentionBudgetExceeded", "SmoothHessianEstimate", "append_retention_record",
    "approximate_flis_from_loss_derivatives", "audit_flis_approximation",
    "compute_flis", "estimate_gaussian_smoothed_hessian", "evaluate_candidate", "explain_candidate_evaluation",
    "sequential_hoeffding_bounds", "sequential_empirical_bernstein_bounds",
    "validate_retention_ledger",
]
