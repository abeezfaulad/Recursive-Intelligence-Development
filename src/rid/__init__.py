"""Legacy ``rid`` compatibility namespace for the RELAVECT framework."""
__version__ = "0.3.0a1"

from .api import Candidate, Hypothesis, RIDFramework, RIDPipeline, RIDRun, ScenarioOutcome

__all__ = [
    "__version__", "Candidate", "Hypothesis", "RIDFramework", "RIDPipeline",
    "RIDRun", "ScenarioOutcome",
]
