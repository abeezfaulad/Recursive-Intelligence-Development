#!/usr/bin/env python3
"""CLI wrapper for the packaged RID paired-cluster power planner."""
from rid.benchmarks.power_planner import (
    approximate_power,
    hoeffding_radius,
    hoeffding_required_clusters,
    main,
    required_clusters,
)

__all__ = [
    "approximate_power",
    "hoeffding_radius",
    "hoeffding_required_clusters",
    "required_clusters",
]

if __name__ == "__main__":
    main()
