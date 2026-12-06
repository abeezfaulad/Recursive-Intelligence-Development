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

    CKEE comparisons are exposed as a separate descriptive operation because
    counterfactual scenario summaries are not automatically causal evidence.
    A hypothesis remains 'proposed' until a researcher explicitly reviews it.
    """

    def __init__(self, initial_state: Mapping, *, framework=None,
                 hypothesis_registry=None):
        self.framework = framework or RIDFramework(initial_state)
        self.hypotheses = hypothesis_registry or HypothesisRegistry()
        self._proposals: dict[str, RegisteredProposal] = {}

    def register_proposal(self, candidate: Candidate, hypothesis: Hypothesis,
                          evidence_refs: Sequence[str]) -> RegisteredProposal:
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be a rid Candidate")
        if not isinstance(hypothesis, Hypothesis):
            raise TypeError("hypothesis must be an SDPE Hypothesis")
        refs = tuple(dict.fromkeys(str(ref).strip() for ref in evidence_refs))
        if not refs or any(not ref for ref in refs):
            raise ValueError("at least one non-empty evidence reference is required")
        if candidate.candidate_id in self._proposals:
            raise ValueError("candidate_id is already registered")
        if hypothesis.hypothesis_id in {h.hypothesis_id for h in self.hypotheses.list()}:
            raise ValueError("hypothesis_id is already registered")
        # Store a fresh record so callers cannot mutate the registry through
        # the original list object after registration.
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
        """Evaluate registered proposals and commit only after validation.

        The caller is responsible for pre-registering a protocol and ensuring
        discovery and validation episodes are disjoint and untouched by tuning.
        """
        proposals = tuple(self._proposals.values())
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
