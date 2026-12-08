"""Reproducible RID synthetic and graph-learning benchmarks."""

def run_gnn_fewshot_benchmark(*args, **kwargs):
    """Lazily run the optional NumPy few-shot GNN benchmark."""
    from .gnn_fewshot import run_benchmark
    return run_benchmark(*args, **kwargs)

from .milestone_harness import (\n    EfficiencyMeasurement,\n    FLISAttributionAudit,\n    FamilyEpisode,\n    RELIABILITY_STRESS_SCENARIOS,\n    REQUIRED_FAMILY_FAMILIES,\n    ReliabilitySummary,\n    RetentionSummary,\n    TaskStream,\n    audit_relational_attribution,\n    make_task_stream,\n    measure_efficiency,\n    paired_family_effects,\n    summarize_reliability,\n    summarize_retention,\n    validate_cross_family_suite,\n)\n\nfrom .structural_episode import (
    MethodOutcome,
    StructuralEpisode,
    StructuralEpisodeResult,
    run_matched_structural_episode,
)

__all__ = [
    "EfficiencyMeasurement",\n    "FLISAttributionAudit",\n    "FamilyEpisode",\n    "RELIABILITY_STRESS_SCENARIOS",\n    "REQUIRED_FAMILY_FAMILIES",\n    "ReliabilitySummary",\n    "RetentionSummary",\n    "TaskStream",\n    "audit_relational_attribution",\n    "make_task_stream",\n    "measure_efficiency",\n    "paired_family_effects",\n    "summarize_reliability",\n    "summarize_retention",\n    "validate_cross_family_suite",\n    "MethodOutcome",
    "StructuralEpisode",
    "StructuralEpisodeResult",
    "run_gnn_fewshot_benchmark",
    "run_matched_structural_episode",
]
