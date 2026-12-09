"""SDPE: evidence-linked hypothesis registry; no automatic truth claims."""
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field


@dataclass
class Hypothesis:
    hypothesis_id: str
    statement: str
    evidence_refs: list[str] = field(default_factory=list)
    status: str = "proposed"
    review_note: str = ""


class HypothesisRegistry:
    """Registry that prevents callers mutating reviewed state through aliases."""

    def __init__(self):
        self._items = {}

    def add(self, hypothesis):
        if not isinstance(hypothesis, Hypothesis):
            raise TypeError("hypothesis must be a Hypothesis")
        if not isinstance(hypothesis.hypothesis_id, str) or not hypothesis.hypothesis_id.strip():
            raise ValueError("hypothesis id is required")
        if not isinstance(hypothesis.statement, str) or not hypothesis.statement.strip():
            raise ValueError("hypothesis statement is required")
        if hypothesis.status != "proposed":
            raise ValueError("new hypotheses must start in proposed status")
        if isinstance(hypothesis.evidence_refs, (str, bytes)) or not isinstance(
            hypothesis.evidence_refs, Sequence
        ):
            raise ValueError("evidence_refs must be a sequence of reference strings")
        if hypothesis.hypothesis_id in self._items:
            raise ValueError("hypothesis id already exists")
        refs = tuple(hypothesis.evidence_refs)
        if any(not isinstance(ref, str) or not ref.strip() for ref in refs):
            raise ValueError("evidence references must be non-empty strings")
        stored = deepcopy(hypothesis)
        stored.evidence_refs = list(dict.fromkeys(ref.strip() for ref in refs))
        self._items[stored.hypothesis_id] = stored

    def attach_evidence(self, hypothesis_id, reference):
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("evidence reference cannot be empty")
        hypothesis = self._get(hypothesis_id)
        if hypothesis.status != "proposed":
            raise ValueError("evidence cannot be changed after hypothesis review")
        normalized = reference.strip()
        if normalized not in hypothesis.evidence_refs:
            hypothesis.evidence_refs.append(normalized)

    def review(self, hypothesis_id, *, accepted, note):
        if not isinstance(accepted, bool):
            raise ValueError("accepted must be a boolean")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("review note is required")
        hypothesis = self._get(hypothesis_id)
        if accepted and not hypothesis.evidence_refs:
            raise ValueError("cannot accept without evidence references")
        hypothesis.status = "supported" if accepted else "rejected"
        hypothesis.review_note = note.strip()
        return deepcopy(hypothesis)

    def list(self):
        return tuple(deepcopy(item) for item in self._items.values())

    def _get(self, hypothesis_id):
        if hypothesis_id not in self._items:
            raise KeyError(f"unknown hypothesis: {hypothesis_id}")
        return self._items[hypothesis_id]


__all__ = ["Hypothesis", "HypothesisRegistry"]
