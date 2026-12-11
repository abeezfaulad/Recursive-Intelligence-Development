"""Structural protocol shared by the in-memory and persistent LKR stores."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Protocol, runtime_checkable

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

    def apply_transaction(
        self,
        evaluation: CandidateEvaluation,
        patch_factory: Callable[[Mapping[str, Any], int], Mapping[str, Any]],
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ) -> KnowledgeVersion:
        """Build a derived patch under the store lock/transaction and append under a version guard.

        Implementations pass a defensive current-state snapshot. Callbacks must
        be side-effect-free because external effects cannot be rolled back.
        """
        ...

    def apply(
        self,
        evaluation: CandidateEvaluation,
        patch: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ) -> KnowledgeVersion:
        """Atomically append a fixed patch guarded by an optional version."""
        ...

    def rollback(self, version: int) -> KnowledgeVersion:
        """Move the current pointer to an existing version."""
        ...


__all__ = ["KnowledgeStoreProtocol"]
