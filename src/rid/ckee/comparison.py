"""CKEE: descriptive comparison of alternative histories."""
from dataclasses import dataclass
from math import isfinite
@dataclass(frozen=True)
class ScenarioOutcome:
    scenario_id:str
    description:str
    measured_utility:float
    is_observed:bool=False
    def __post_init__(self):
        if not self.scenario_id.strip() or not isfinite(self.measured_utility): raise ValueError("invalid scenario outcome")
@dataclass(frozen=True)
class ScenarioComparison:
    baseline_id:str
    alternative_id:str
    utility_difference:float
    interpretation:str="descriptive comparison; not a causal estimate"
def compare_scenarios(baseline,alternative):
    return ScenarioComparison(baseline.scenario_id,alternative.scenario_id,alternative.measured_utility-baseline.measured_utility)
__all__=["ScenarioOutcome","ScenarioComparison","compare_scenarios"]
