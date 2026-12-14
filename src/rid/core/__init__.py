"""Core FLIS, evaluation, audit, and retention APIs."""
from .decision_audit import audit_flis_approximation, explain_candidate_evaluation
from .evaluation import Candidate, CandidateEvaluation, evaluate_candidate
from .flis import FLISResult, MAX_INTERVENTIONS, compute_flis
from .flis_v2 import (
    FLISV2Error,
    compute_flis_v2,
    compute_flis_v2_json,
    flis_v2_error_envelope,
    serialize_flis_v2_error,
)
from .flis_approx import (
    FLISApproximation,
    FullFaceThirdDerivativeCertificate,
    FLISRegularityCertificate,
    approximate_flis_from_loss_derivatives,
    binary_logistic_affine_third_derivative_bound,
)
from .sequential import sequential_empirical_bernstein_bounds, sequential_hoeffding_bounds
from .retention import (
    LEDGER_KEY,
    RetentionBudgetExceeded,
    append_retention_record,
    validate_retention_ledger,
)

__all__ = [
    "Candidate", "CandidateEvaluation", "FLISApproximation", "FullFaceThirdDerivativeCertificate", "FLISRegularityCertificate", "FLISResult",
    "LEDGER_KEY", "MAX_INTERVENTIONS", "RetentionBudgetExceeded", "append_retention_record",
    "approximate_flis_from_loss_derivatives", "binary_logistic_affine_third_derivative_bound", "audit_flis_approximation",
    "compute_flis", "compute_flis_v2", "compute_flis_v2_json", "FLISV2Error",
    "flis_v2_error_envelope", "serialize_flis_v2_error", "evaluate_candidate", "explain_candidate_evaluation",
    "sequential_hoeffding_bounds", "sequential_empirical_bernstein_bounds",
    "validate_retention_ledger",
]
