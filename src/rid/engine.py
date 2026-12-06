"""Integrated, evaluator-driven RID research loop."""
from dataclasses import dataclass
from statistics import NormalDist

from rid.asse.selection import rank_candidates
from rid.core.evaluation import CandidateEvaluation, evaluate_candidate
from rid.lkr.store import VersionedKnowledgeStore


@dataclass(frozen=True)
class RIDRun:
    evaluations: tuple[CandidateEvaluation, ...]
    selected: CandidateEvaluation | None
    committed_version: int | None


class RIDFramework:
    """Coordinate proposals, evaluation, and guarded state commits.

    The one-stage evaluate_and_apply API is exploratory. For confirmatory
    experiments, prefer evaluate_and_apply_validated with disjoint discovery
    and validation task episodes. The API cannot prove sample independence;
    that property belongs to the experimental protocol.
    """

    def __init__(
        self,
        initial_state,
        *,
        retention_weight=1.0,
        retention_budget=0.1,
        confidence_z=1.645,
        familywise_alpha=0.05,
        knowledge_store=None,
    ):
        if not 0 < familywise_alpha < 1:
            raise ValueError("familywise_alpha must be between zero and one")
        self.knowledge = (
            knowledge_store
            if knowledge_store is not None
            else VersionedKnowledgeStore(initial_state)
        )
        self.retention_weight = retention_weight
        self.retention_budget = retention_budget
        self.confidence_z = confidence_z
        self.familywise_alpha = familywise_alpha

    def _evaluate(self, candidates, evaluator):
        if not candidates:
            return ()
        # Bonferroni-adjust both one-sided bounds across every proposal.
        adjusted_z = NormalDist().inv_cdf(
            1 - self.familywise_alpha / (2 * len(candidates))
        )
        reports = []
        for candidate in candidates:
            samples = evaluator(candidate)
            reports.append(
                evaluate_candidate(
                    candidate,
                    samples["future_gains"],
                    samples["old_task_damages"],
                    retention_weight=self.retention_weight,
                    retention_budget=self.retention_budget,
                    confidence_z=max(self.confidence_z, adjusted_z),
                )
            )
        return tuple(rank_candidates(reports))

    @staticmethod
    def _patch_for(evaluation):
        patch = {"last_applied_candidate": evaluation.candidate.candidate_id}
        if evaluation.candidate.payload:
            patch["last_candidate_payload"] = evaluation.candidate.payload
        return patch

    def evaluate_and_apply(self, candidates, evaluator):
        """One-stage exploratory selection; not independent confirmation."""
        reports = self._evaluate(candidates, evaluator)
        selected = next((item for item in reports if item.accepted), None)
        version = None
        if selected is not None:
            version = self.knowledge.apply(
                selected, self._patch_for(selected)
            ).version
        return RIDRun(reports, selected, version)

    def evaluate_and_apply_validated(
        self, candidates, discovery_evaluator, validation_evaluator
    ):
        """Commit only after discovery selection and a fresh validation pass.

        Both evaluators return paired future_gains and old_task_damages.
        Validation is called for at most one candidate: the highest-ranked
        candidate that passed discovery. Failed validation causes abstention.

        The caller must ensure discovery and validation episodes are disjoint,
        query labels are not used for proposal generation, and validation was
        not used for tuning. This method cannot verify those design properties.
        """
        discovery_reports = self._evaluate(candidates, discovery_evaluator)
        proposed = next(
            (item for item in discovery_reports if item.accepted), None
        )
        if proposed is None:
            return RIDRun(discovery_reports, None, None)

        validation_samples = validation_evaluator(proposed.candidate)
        validation = evaluate_candidate(
            proposed.candidate,
            validation_samples["future_gains"],
            validation_samples["old_task_damages"],
            retention_weight=self.retention_weight,
            retention_budget=self.retention_budget,
            confidence_z=self.confidence_z,
        )
        reports = discovery_reports + (validation,)
        if not validation.accepted:
            return RIDRun(reports, None, None)

        version = self.knowledge.apply(
            validation, self._patch_for(validation)
        ).version
        return RIDRun(reports, validation, version)


__all__ = ["RIDFramework", "RIDRun"]
