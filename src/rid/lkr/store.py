"""LKR: guarded in-memory version store with atomic commits and rollback."""
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Mapping

from rid.core.evaluation import CandidateEvaluation, validate_candidate_evaluation_decision


class ConcurrentKnowledgeUpdate(RuntimeError):
    """Raised when a commit was evaluated against a stale knowledge version."""


@dataclass(frozen=True)
class KnowledgeVersion:
    version: int
    state: Mapping[str, Any]
    parent_version: int | None
    change_id: str


class VersionedKnowledgeStore:
    def __init__(self, initial_state):
        if not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping")
        self._lock = RLock()
        self._versions = [
            KnowledgeVersion(0, deepcopy(dict(initial_state)), None, "initial")
        ]
        self._current = 0

    @property
    def current(self):
        with self._lock:
            item = self._versions[self._current]
            return KnowledgeVersion(
                item.version,
                deepcopy(dict(item.state)),
                item.parent_version,
                item.change_id,
            )

    @property
    def history(self):
        with self._lock:
            return tuple(
                KnowledgeVersion(
                    version.version,
                    deepcopy(dict(version.state)),
                    version.parent_version,
                    version.change_id,
                )
                for version in self._versions
            )

    def apply_transaction(
        self,
        evaluation: CandidateEvaluation,
        patch_factory: Callable[[Mapping[str, Any], int], Mapping[str, Any]],
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ):
        """Build and apply a patch atomically against the current state.

        patch_factory receives a defensive state snapshot and the unique next
        version number. It runs while the store lock is held, so read-modify-
        write invariants (including retention ledgers) cannot lose concurrent
        updates. expected_version makes stale evaluations fail closed.
        """
        validate_candidate_evaluation_decision(
            evaluation,
            retention_weight=retention_weight,
            retention_budget=retention_budget,
        )
        if not evaluation.accepted:
            raise ValueError("cannot apply a candidate that failed evaluation gates")
        if not callable(patch_factory):
            raise TypeError("patch_factory must be callable")

        if expected_version is not None and (
            isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0
        ):
            raise ValueError("expected_version must be a non-negative integer or None")

        with self._lock:
            if expected_version is not None and self._current != expected_version:
                raise ConcurrentKnowledgeUpdate(
                    f"knowledge changed during evaluation: expected version "
                    f"{expected_version}, current version {self._current}"
                )

            candidate_id = evaluation.candidate.candidate_id
            if any(
                item.change_id == candidate_id for item in self._versions[1:]
            ):
                raise ValueError(f"candidate {candidate_id!r} has already been committed")

            current_state = deepcopy(dict(self._versions[self._current].state))
            next_version = len(self._versions)
            patch = patch_factory(deepcopy(current_state), next_version)
            if not isinstance(patch, Mapping):
                raise TypeError("patch_factory must return a mapping")
            if any(not isinstance(key, str) for key in patch):
                raise ValueError("commit patch keys must be strings")

            updated_state = current_state
            updated_state.update(deepcopy(dict(patch)))
            version = KnowledgeVersion(
                next_version, updated_state, self._current, candidate_id
            )
            self._versions.append(version)
            self._current = next_version
            return KnowledgeVersion(
                version.version,
                deepcopy(dict(version.state)),
                version.parent_version,
                version.change_id,
            )

    def apply(
        self,
        evaluation: CandidateEvaluation,
        patch,
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ):
        """Apply a fixed patch atomically; use apply_transaction for derived patches."""
        if not isinstance(patch, Mapping):
            raise TypeError("patch must be a mapping")
        return self.apply_transaction(
            evaluation,
            lambda _state, _next_version: patch,
            expected_version=expected_version,
            retention_weight=retention_weight,
            retention_budget=retention_budget,
        )

    def rollback(self, version):
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("version must be a non-negative integer")
        with self._lock:
            if version < 0 or version >= len(self._versions):
                raise ValueError("unknown knowledge version")
            self._current = version
            item = self._versions[self._current]
            return KnowledgeVersion(
                item.version,
                deepcopy(dict(item.state)),
                item.parent_version,
                item.change_id,
            )


__all__ = [
    "ConcurrentKnowledgeUpdate",
    "KnowledgeVersion",
    "VersionedKnowledgeStore",
]
