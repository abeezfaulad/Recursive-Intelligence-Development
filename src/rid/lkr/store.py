"""LKR: guarded in-memory version store with rollback."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping
from rid.core.evaluation import CandidateEvaluation
@dataclass(frozen=True)
class KnowledgeVersion:
    version:int
    state:Mapping[str,Any]
    parent_version:int|None
    change_id:str
class VersionedKnowledgeStore:
    def __init__(self,initial_state):
        if not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping")
        self._versions=[KnowledgeVersion(0,deepcopy(dict(initial_state)),None,"initial")]
        self._current=0
    @property
    def current(self):
        item=self._versions[self._current]
        return KnowledgeVersion(item.version,deepcopy(dict(item.state)),item.parent_version,item.change_id)
    @property
    def history(self):
        return tuple(KnowledgeVersion(v.version,deepcopy(dict(v.state)),v.parent_version,v.change_id) for v in self._versions)
    def apply(self,evaluation:CandidateEvaluation,patch):
        if not isinstance(evaluation, CandidateEvaluation):
            raise TypeError("evaluation must be a CandidateEvaluation")
        if not isinstance(patch, Mapping):
            raise TypeError("patch must be a mapping")
        if not evaluation.accepted: raise ValueError("cannot apply a candidate that failed evaluation gates")
        state=deepcopy(dict(self.current.state)); state.update(deepcopy(dict(patch)))
        v=KnowledgeVersion(len(self._versions),state,self._current,evaluation.candidate.candidate_id)
        self._versions.append(v); self._current=v.version
        # Return a defensive snapshot, matching the SQLite store contract.
        return self.current
    def rollback(self,version):
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("version must be an integer")
        if version<0 or version>=len(self._versions): raise ValueError("unknown knowledge version")
        self._current=version; return self.current
__all__=["KnowledgeVersion","VersionedKnowledgeStore"]
