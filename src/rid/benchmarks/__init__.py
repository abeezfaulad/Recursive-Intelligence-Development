"""Reproducible RID synthetic and graph-learning benchmarks."""

def run_gnn_fewshot_benchmark(*args, **kwargs):
    """Lazily run the optional NumPy few-shot GNN benchmark."""
    from .gnn_fewshot import run_benchmark
    return run_benchmark(*args, **kwargs)

__all__ = ["run_gnn_fewshot_benchmark"]
