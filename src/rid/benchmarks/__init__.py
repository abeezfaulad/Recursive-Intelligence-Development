"""Reproducible RID synthetic and graph-learning benchmarks."""

def run_gnn_fewshot_benchmark(*args, **kwargs):
    """Lazily run the optional NumPy few-shot GNN benchmark."""
    from .gnn_fewshot import run_benchmark
    return run_benchmark(*args, **kwargs)

from .structural_episode import (
    MethodOutcome,
    StructuralEpisode,
    StructuralEpisodeResult,
    run_matched_structural_episode,
)

__all__ = [
    "MethodOutcome",
    "StructuralEpisode",
    "StructuralEpisodeResult",
    "run_gnn_fewshot_benchmark",
    "run_matched_structural_episode",
]
