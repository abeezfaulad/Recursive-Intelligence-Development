"""Regression tests for the v2.1 bounded observation contract."""
import random

from rid.benchmarks.synthetic_v2 import (
    Config,
    _actions,
    _cost_samples,
    _make_world,
    _old_damage_samples,
)


def test_damage_observations_are_unbiased_and_bounded_for_each_action():
    cfg = Config(candidates=4)
    world = _make_world(random.Random(17), cfg)
    rng = random.Random(18)
    samples = _old_damage_samples(rng, cfg, world, 5000)
    true_damage = world[2]

    for action in _actions(cfg.candidates):
        truth = sum(true_damage[i] for i in action)
        values = [row[action] for row in samples]
        assert all(truth - 0.08 <= value <= truth + 0.08 for value in values)
        assert abs(sum(values) / len(values) - truth) < 0.003


def test_cost_observations_are_unbiased_and_bounded_for_each_action():
    cfg = Config(candidates=4)
    world = _make_world(random.Random(27), cfg)
    rng = random.Random(28)
    samples = _cost_samples(rng, cfg, world, 5000)
    true_cost = world[3]

    for action in _actions(cfg.candidates):
        truth = sum(true_cost[i] for i in action)
        values = [row[action] for row in samples]
        assert all(truth - 0.015 <= value <= truth + 0.015 for value in values)
        assert abs(sum(values) / len(values) - truth) < 0.001


def test_noop_has_exactly_zero_damage_and_cost():
    cfg = Config(candidates=4)
    world = _make_world(random.Random(37), cfg)
    damage = _old_damage_samples(random.Random(38), cfg, world, 100)
    costs = _cost_samples(random.Random(39), cfg, world, 100)

    assert all(row[()] == 0.0 for row in damage)
    assert all(row[()] == 0.0 for row in costs)
