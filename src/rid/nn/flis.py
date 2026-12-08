"""Exact FLIS evaluation over immutable neural-model state interventions."""
from __future__ import annotations

from itertools import combinations
import math
from typing import Callable, Hashable, Mapping

from rid.core.flis import FLISResult, compute_flis
from .state import ModelState


StateIntervention = Callable[[ModelState], ModelState]
StateLossEvaluator = Callable[[ModelState], float]


def compute_state_flis(
    base_state: ModelState,
    interventions: Mapping[Hashable, StateIntervention],
    loss_evaluator: StateLossEvaluator,
    *,
    max_interventions: int = 8,
) -> FLISResult:
    """Compute exact Möbius interactions for model-state interventions.

    Every coalition starts from the exact same immutable base_state. Its
    interventions are applied in mapping insertion order. The caller's loss
    evaluator must use the same fixed evaluation data and protocol for every
    coalition; this function does not enforce a held-out split or establish
    future-task transfer.

    Exact evaluation requires 2**k calls to loss_evaluator. The default cap
    prevents accidental exponential runs; raise it only with an explicit
    compute budget.
    """
    if not isinstance(base_state, ModelState):
        raise TypeError("base_state must be a ModelState")
    if not isinstance(interventions, Mapping):
        raise TypeError("interventions must be a mapping")
    if not callable(loss_evaluator):
        raise TypeError("loss_evaluator must be callable")
    if not isinstance(max_interventions, int) or max_interventions < 0:
        raise ValueError("max_interventions must be a non-negative integer")
    items = tuple(interventions)
    if len(items) > max_interventions:
        raise ValueError(
            f"{len(items)} interventions exceed max_interventions={max_interventions}; "
            f"exact FLIS requires {2 ** len(items)} coalition evaluations"
        )
    if any(not callable(interventions[item]) for item in items):
        raise TypeError("every intervention must be callable")

    losses = {}
    for size in range(len(items) + 1):
        for members in combinations(items, size):
            coalition = frozenset(members)
            state = base_state
            for item in items:
                if item in coalition:
                    state = interventions[item](state)
                    if not isinstance(state, ModelState):
                        raise TypeError(f"intervention {item!r} must return a ModelState")
                    architecture = (
                        state.input_dim, state.output_dim, state.hidden_dims, state.task
                    )
                    expected = (
                        base_state.input_dim, base_state.output_dim,
                        base_state.hidden_dims, base_state.task,
                    )
                    if architecture != expected:
                        raise ValueError(f"intervention {item!r} changed the model architecture")
            loss = float(loss_evaluator(state))
            if not math.isfinite(loss):
                raise ValueError("loss_evaluator must return finite scalar losses")
            losses[coalition] = loss
    return compute_flis(losses, items)


__all__ = ["StateIntervention", "StateLossEvaluator", "compute_state_flis"]
