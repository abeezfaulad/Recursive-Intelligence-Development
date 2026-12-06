"""SDPE: evidence-linked hypothesis registry; no automatic truth claims."""
from dataclasses import dataclass,field
@dataclass
class Hypothesis:
    hypothesis_id:str
    statement:str
    evidence_refs:list[str]=field(default_factory=list)
    status:str="proposed"
    review_note:str=""
class HypothesisRegistry:
    def __init__(self): self._items={}
    def add(self,h):
        if not h.hypothesis_id.strip() or not h.statement.strip(): raise ValueError("hypothesis id and statement required")
        if h.hypothesis_id in self._items: raise ValueError("hypothesis id already exists")
        self._items[h.hypothesis_id]=h
    def attach_evidence(self,hid,ref):
        if not ref.strip(): raise ValueError("evidence reference cannot be empty")
        h=self._get(hid)
        if ref not in h.evidence_refs: h.evidence_refs.append(ref)
    def review(self,hid,*,accepted,note):
        h=self._get(hid)
        if accepted and not h.evidence_refs: raise ValueError("cannot accept without evidence references")
        h.status="supported" if accepted else "rejected"; h.review_note=note; return h
    def list(self): return tuple(self._items.values())
    def _get(self,hid):
        if hid not in self._items: raise KeyError(f"unknown hypothesis: {hid}")
        return self._items[hid]
__all__=["Hypothesis","HypothesisRegistry"]
