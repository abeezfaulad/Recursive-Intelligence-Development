"""Structural protocol shared by the in-memory and persistent LKR stores."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from rid.core.evaluation import CandidateEvaluation
from .store import KnowledgeVersion


@runtime_checkable
class KnowledgeStoreProtocol(Protocol):
    """Contract required by RIDFramework for versioned knowledge storage.

    Implementations expose defensive snapshots. Applying a patch must create
    one new version only for an accepted evaluation; rollback changes the
    current pointer without deleting history. Durability and serialization
    guarantees remain implementation-specific.
    """

    @property
    def current(self) -> KnowledgeVersion:
        """Return a defensive snapshot of the current version."""
        ...

    @property
    def history(self) -> tuple[KnowledgeVersion, ...]:
        """Return defensive snapshots of all known versions."""
        ...

    def apply(
        self, evaluation: CandidateEvaluation, patch: Mapping[str, Any]
    ) -> KnowledgeVersion:
        """Atomically append a patch guarded by an accepted evaluation."""
        ...

    def rollback(self, version: int) -> KnowledgeVersion:
        """Move the current pointer to an existing version."""
        ...


__all__ = ["KnowledgeStoreProtocol"]
