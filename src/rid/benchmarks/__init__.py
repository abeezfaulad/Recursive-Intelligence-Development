"""Reproducible RID synthetic, graph-learning, and milestone benchmarks."""

def run_gnn_fewshot_benchmark(*args, **kwargs):
    """Lazily run the optional NumPy few-shot GNN benchmark."""
    from .gnn_fewshot import run_benchmark
    return run_benchmark(*args, **kwargs)


from .milestone_harness import (
    EfficiencyMeasurement,
    FLISAttributionAudit,
    FamilyEpisode,
    RELIABILITY_STRESS_SCENARIOS,
    REQUIRED_FAMILY_FAMILIES,
    ReliabilitySummary,
    RetentionSummary,
    TaskStream,
    audit_relational_attribution,
    make_task_stream,
    measure_efficiency,
    paired_family_effects,
    summarize_reliability,
    summarize_retention,
    validate_cross_family_suite,
)
from .structural_episode import (
    MethodOutcome,
    StructuralEpisode,
    StructuralEpisodeResult,
    run_matched_structural_episode,
)

__all__ = [
    "EfficiencyMeasurement",
    "FLISAttributionAudit",
    "FamilyEpisode",
    "RELIABILITY_STRESS_SCENARIOS",
    "REQUIRED_FAMILY_FAMILIES",
    "ReliabilitySummary",
    "RetentionSummary",
    "TaskStream",
    "audit_relational_attribution",
    "make_task_stream",
    "measure_efficiency",
    "paired_family_effects",
    "summarize_reliability",
    "summarize_retention",
    "validate_cross_family_suite",
    "MethodOutcome",
    "StructuralEpisode",
    "StructuralEpisodeResult",
    "run_gnn_fewshot_benchmark",
    "run_matched_structural_episode",
]
