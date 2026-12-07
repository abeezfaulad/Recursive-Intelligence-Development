"""Validated bridge between RID structure proposals and learning evaluation."""
from __future__ import annotations

from typing import Callable, Iterable

from rid.core.evaluation import Candidate
from rid.engine import RIDFramework, RIDRun
from rid.structure import RIDStructure, StructuralIntervention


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


__all__ = ["StructuralLearningBridge"]
