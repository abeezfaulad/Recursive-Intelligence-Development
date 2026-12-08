import pytest
from rid.benchmarks.adaptive_flis import select_adaptive_flis

def samples(values, n=10000):
    return {action: [value] * n for action, value in values.items()}

def test_singleton_remains_eligible_when_pair_is_bad():
    gain = samples({(): 0.0, (0,): 0.7, (1,): 0.1, (0, 1): 0.6})
    damage = samples({(): 0.0, (0,): 0.02, (1,): 0.02, (0, 1): 0.05})
    cost = samples({(): 0.0, (0,): 0.01, (1,): 0.01, (0, 1): 0.03})
    result = select_adaptive_flis(gain, damage, cost, gain, damage, cost,
                                  retention_budget=0.5)
    assert result.action == (0,) and result.admitted

def test_independent_validation_can_reject_discovery_candidate():
    gd = samples({(): 0.0, (0,): 0.3, (1,): 0.1, (0, 1): 0.2})
    dd = samples({(): 0.0, (0,): 0.02, (1,): 0.02, (0, 1): 0.03})
    cd = samples({(): 0.0, (0,): 0.01, (1,): 0.01, (0, 1): 0.02})
    gv = samples({(): 0.0, (0,): 0.01, (1,): 0.01, (0, 1): 0.01})
    result = select_adaptive_flis(gd, dd, cd, gv, dd, cd)
    assert not result.admitted and result.action == ()

def test_utility_interaction_is_reported_separately():
    gain = samples({(): 0.0, (0,): 0.2, (1,): 0.2, (0, 1): 0.6})
    damage = samples({(): 0.0, (0,): 0.01, (1,): 0.01, (0, 1): 0.01})
    cost = samples({(): 0.0, (0,): 0.01, (1,): 0.01, (0, 1): 0.01})
    result = select_adaptive_flis(gain, damage, cost, gain, damage, cost,
                                  retention_weight=0.5, retention_budget=0.5)
    assert result.utility_dividends[(0, 1)] > 0
    assert result.reward_dividends[(0, 1)] > 0

def test_nonfinite_observations_rejected():
    data = {(): [0.0], (0,): [float("nan")]}
    with pytest.raises(ValueError):
        select_adaptive_flis(data, data, data, data, data, data)
