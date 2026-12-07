"""Validated bridge between RID structure proposals and learning evaluation."""
from __future__ import annotations

from itertools import combinations
from math import isfinite
from typing import Callable, Iterable

from rid.core.evaluation import Candidate
from rid.core.flis import FLISResult, compute_flis
from rid.engine import RIDFramework, RIDRun
from rid.structure import RIDStructure, StructuralIntervention


def compute_structural_flis(
    base_structure: RIDStructure,
    interventions: Iterable[StructuralIntervention],
    loss_evaluator: Callable[[RIDStructure], float],
    *,
    max_interventions: int = 8,
) -> FLISResult:
    """Measure exact interactions among structural interventions.

    Every coalition starts from the same immutable base structure. Interventions
    are applied in their supplied order, and loss_evaluator must use the same
    fixed support/query protocol for every coalition. The function evaluates
    all 2**k coalitions, including the empty baseline. It does not itself train
    a model or guarantee that lower discovery loss transfers to future tasks.
    """
    if not isinstance(base_structure, RIDStructure):
        raise TypeError("base_structure must be a RIDStructure")
    if not callable(loss_evaluator):
        raise TypeError("loss_evaluator must be callable")
    if not isinstance(max_interventions, int) or max_interventions < 0:
        raise ValueError("max_interventions must be a non-negative integer")
    items = tuple(interventions)
    if len(items) > max_interventions:
        raise ValueError(
            f"{len(items)} interventions exceed max_interventions={max_interventions}"
        )
    if len({item.intervention_id for item in items}) != len(items):
        raise ValueError("intervention identifiers must be unique")
    if any(not isinstance(item, StructuralIntervention) for item in items):
        raise TypeError("interventions must contain StructuralIntervention values")

    losses = {}
    identifiers = tuple(item.intervention_id for item in items)
    for size in range(len(items) + 1):
        for selected_indices in combinations(range(len(items)), size):
            selected = set(selected_indices)
            coalition = frozenset(
                identifiers[index] for index in selected_indices
            )
            # Always begin from the exact same base graph; no coalition can
            # inherit another coalition's mutations.
            structure = base_structure
            for index, intervention in enumerate(items):
                if index in selected:
                    structure = intervention.apply(structure)
            value = float(loss_evaluator(structure))
            if not isfinite(value):
                raise ValueError("loss_evaluator must return finite scalar losses")
            losses[coalition] = value
    return compute_flis(losses, identifiers)


class StructuralLearningBridge:
    """Evaluate relationship edits on discovery tasks and validate before commit.

    Evaluators receive (candidate, proposed_structure) and return the
    future_gains and old_task_damages vectors expected by RIDFramework.
    Discovery performance is never treated as confirmation: the framework
    requires a separate validation evaluator before committing a change.

    The graph feature map can expose pairwise interactions between relation
    features. Downstream model fitting remains the evaluator's responsibility.
    """

    STATE_KEY = "rid_structure"

    def __init__(self, initial_structure: RIDStructure, **framework_options):
        if not isinstance(initial_structure, RIDStructure):
            raise TypeError("initial_structure must be a RIDStructure")
        self._interventions: dict[str, StructuralIntervention] = {}
        self.framework = RIDFramework(
            {self.STATE_KEY: initial_structure.to_dict()},
            candidate_commit_transform=self._commit_transform,
            **framework_options,
        )

    @property
    def current_structure(self) -> RIDStructure:
        state = self.framework.knowledge.current.state
        return RIDStructure.from_dict(state[self.STATE_KEY])

    @property
    def history(self):
        """Versioned framework history, including serialized structures."""
        return self.framework.knowledge.history

    def register(self, intervention: StructuralIntervention, *,
                 description: str | None = None, cost: float = 0.0) -> Candidate:
        if not isinstance(intervention, StructuralIntervention):
            raise TypeError("intervention must be a StructuralIntervention")
        if intervention.intervention_id in self._interventions:
            raise ValueError("intervention_id is already registered")
        intervention.apply(self.current_structure)
        self._interventions[intervention.intervention_id] = intervention
        return Candidate(
            candidate_id=intervention.intervention_id,
            description=description or (
                f"{intervention.operation} relationship "
                f"{intervention.relationship.source}->"
                f"{intervention.relationship.target}"
            ),
            cost=cost,
            payload=intervention.intervention_id,
        )

    def proposed_structure(self, candidate: Candidate) -> RIDStructure:
        try:
            intervention = self._interventions[candidate.candidate_id]
        except KeyError as exc:
            raise ValueError("candidate was not registered with this bridge") from exc
        return intervention.apply(self.current_structure)

    def _commit_transform(self, candidate: Candidate, state: dict) -> dict:
        try:
            intervention = self._interventions[candidate.candidate_id]
        except KeyError as exc:
            raise ValueError("cannot commit an unregistered structural candidate") from exc
        current = RIDStructure.from_dict(state[self.STATE_KEY])
        updated = intervention.apply(current)
        return {self.STATE_KEY: updated.to_dict()}

    def run_validated(self, candidates: Iterable[Candidate],
                      discovery_evaluator: Callable,
                      validation_evaluator: Callable) -> RIDRun:
        """Discover, independently validate, and only then commit one edit."""
        candidates = tuple(candidates)
        for candidate in candidates:
            if candidate.candidate_id not in self._interventions:
                raise ValueError(f"candidate {candidate.candidate_id!r} was not registered")

        def wrap(evaluator):
            def evaluate(candidate):
                return evaluator(candidate, self.proposed_structure(candidate))
            return evaluate

        return self.framework.evaluate_and_apply_validated(
            candidates, wrap(discovery_evaluator), wrap(validation_evaluator)
        )


__all__ = ["StructuralLearningBridge", "compute_structural_flis"]
