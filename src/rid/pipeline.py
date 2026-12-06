"""Evidence-linked orchestration across the five RID research modules.

This is a research workflow coordinator, not an autonomous learner. It does
not execute proposal payloads, establish evidence truth, or verify that
discovery and validation samples are independent.
"""
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from rid.ckee import ScenarioComparison, ScenarioOutcome, compare_scenarios
from rid.core.evaluation import Candidate
from rid.engine import RIDFramework, RIDRun
from rid.sdpe import Hypothesis, HypothesisRegistry


@dataclass(frozen=True)
class RegisteredProposal:
    candidate: Candidate
    hypothesis_id: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class PipelineRun:
    proposal_ids: tuple[str, ...]
    engine_run: RIDRun


class RIDPipeline:
    """Connect SDPE evidence records, ASSE/SFS selection, and LKR commits.

    CKEE comparisons are separate descriptive operations, not causal evidence.
    Every hypothesis must receive an explicit researcher-supported review
    before the pipeline will evaluate its candidate.
    """

    def __init__(self, initial_state: Mapping, *, framework=None,
                 hypothesis_registry=None):
        self.framework = framework if framework is not None else RIDFramework(initial_state)
        self.hypotheses = (
            hypothesis_registry if hypothesis_registry is not None
            else HypothesisRegistry()
        )
        self._proposals: dict[str, RegisteredProposal] = {}

    def register_proposal(self, candidate: Candidate, hypothesis: Hypothesis,
                          evidence_refs: Sequence[str]) -> RegisteredProposal:
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be a rid Candidate")
        if not isinstance(hypothesis, Hypothesis):
            raise TypeError("hypothesis must be an SDPE Hypothesis")
        raw_refs = tuple(evidence_refs)
        if not raw_refs or any(not isinstance(ref, str) or not ref.strip() for ref in raw_refs):
            raise ValueError("at least one non-empty string evidence reference is required")
        refs = tuple(dict.fromkeys(ref.strip() for ref in raw_refs))
        if candidate.candidate_id in self._proposals:
            raise ValueError("candidate_id is already registered")
        if hypothesis.hypothesis_id in {h.hypothesis_id for h in self.hypotheses.list()}:
            raise ValueError("hypothesis_id is already registered")
        record = Hypothesis(hypothesis.hypothesis_id, hypothesis.statement)
        self.hypotheses.add(record)
        for ref in refs:
            self.hypotheses.attach_evidence(record.hypothesis_id, ref)
        proposal = RegisteredProposal(candidate, record.hypothesis_id, refs)
        self._proposals[candidate.candidate_id] = proposal
        return proposal

    def review_hypothesis(self, hypothesis_id: str, *, accepted: bool,
                          note: str) -> Hypothesis:
        """Record an explicit researcher decision; no automatic promotion."""
        return self.hypotheses.review(hypothesis_id, accepted=accepted, note=note)

    def run_validated(self, discovery_evaluator: Callable,
                      validation_evaluator: Callable) -> PipelineRun:
        """Evaluate proposals only after explicit evidence review.

        The caller is responsible for pre-registering a protocol and ensuring
        discovery and validation episodes are disjoint and untouched by tuning.
        """
        proposals = tuple(self._proposals.values())
        for proposal in proposals:
            hypothesis = next(
                h for h in self.hypotheses.list()
                if h.hypothesis_id == proposal.hypothesis_id
            )
            if hypothesis.status != "supported":
                raise ValueError(
                    f"hypothesis {hypothesis.hypothesis_id!r} requires explicit "
                    "researcher-supported review before evaluation"
                )
        candidates = [proposal.candidate for proposal in proposals]
        engine_run = self.framework.evaluate_and_apply_validated(
            candidates, discovery_evaluator, validation_evaluator
        )
        return PipelineRun(tuple(c.candidate_id for c in candidates), engine_run)

    @staticmethod
    def compare_scenarios(baseline: ScenarioOutcome,
                          alternative: ScenarioOutcome) -> ScenarioComparison:
        """Return a descriptive difference, not a causal-effect estimate."""
        return compare_scenarios(baseline, alternative)


__all__ = ["RegisteredProposal", "PipelineRun", "RIDPipeline"]
