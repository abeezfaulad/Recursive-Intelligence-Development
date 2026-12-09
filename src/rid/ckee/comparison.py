"""CKEE: descriptive comparison of alternative histories."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class ScenarioOutcome:
    scenario_id: str
    description: str
    measured_utility: float
    is_observed: bool = False

    def __post_init__(self):
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id is required")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("scenario description is required")
        if isinstance(self.measured_utility, bool) or not isinstance(self.measured_utility, Real):
            raise ValueError("scenario utility must be a finite real number")
        utility = float(self.measured_utility)
        if not isfinite(utility):
            raise ValueError("scenario utility must be a finite real number")
        object.__setattr__(self, "measured_utility", utility)
        if not isinstance(self.is_observed, bool):
            raise ValueError("is_observed must be a boolean")


@dataclass(frozen=True)
class ScenarioComparison:
    baseline_id: str
    alternative_id: str
    utility_difference: float
    interpretation: str = "descriptive comparison; not a causal estimate"
    baseline_is_observed: bool = False
    alternative_is_observed: bool = False


def compare_scenarios(baseline, alternative):
    if not isinstance(baseline, ScenarioOutcome) or not isinstance(alternative, ScenarioOutcome):
        raise TypeError("both scenarios must be ScenarioOutcome instances")
    if baseline.is_observed and alternative.is_observed:
        interpretation = "descriptive comparison of observed outcomes; not a causal estimate"
    elif not baseline.is_observed and not alternative.is_observed:
        interpretation = "descriptive comparison of simulated outcomes; not a causal estimate"
    else:
        interpretation = "mixed observed/simulated comparison; not a causal estimate"
    return ScenarioComparison(
        baseline.scenario_id,
        alternative.scenario_id,
        alternative.measured_utility - baseline.measured_utility,
        interpretation,
        baseline.is_observed,
        alternative.is_observed,
    )


__all__ = ["ScenarioOutcome", "ScenarioComparison", "compare_scenarios"]
