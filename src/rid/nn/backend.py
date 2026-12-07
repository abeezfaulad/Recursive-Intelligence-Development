"""Backend contracts and registry for RID's neural-network API.

Backends are loaded lazily: importing RID never imports NumPy, PyTorch, or
another optional compute framework.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class BackendCapabilities:
    """Declared capabilities; declarations are descriptive, not benchmarks."""

    devices: tuple[str, ...] = ("cpu",)
    automatic_differentiation: bool = False
    gpu_execution: bool = False
    distributed_execution: bool = False
    mixed_precision: bool = False


@runtime_checkable
class ModelBackend(Protocol):
    """Contract implemented by a RID model backend."""

    name: str
    capabilities: BackendCapabilities

    def create_model(self, **kwargs: Any) -> Any:
        """Construct a model using this backend."""


_REGISTRY: dict[str, ModelBackend] = {}
_LOCK = RLock()


def register_backend(backend: ModelBackend, *, replace: bool = False) -> None:
    """Register a backend implementation.

    A backend must expose a non-empty name, BackendCapabilities instance, and
    callable create_model method. Existing registrations are protected unless
    replace=True is explicitly requested.
    """
    name = getattr(backend, "name", None)
    capabilities = getattr(backend, "capabilities", None)
    factory = getattr(backend, "create_model", None)
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("backend.name must be a non-empty trimmed string")
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("backend.capabilities must be BackendCapabilities")
    if not callable(factory):
        raise TypeError("backend.create_model must be callable")
    with _LOCK:
        if name in _REGISTRY and not replace:
            raise ValueError(f"backend {name!r} is already registered")
        _REGISTRY[name] = backend


def _ensure_builtin_backends() -> None:
    with _LOCK:
        if "numpy" in _REGISTRY:
            return

        class NumpyBackend:
            name = "numpy"
            capabilities = BackendCapabilities()

            def create_model(self, **kwargs: Any):
                from .model import RIDModel

                return RIDModel(**kwargs)

        _REGISTRY["numpy"] = NumpyBackend()


def available_backends() -> tuple[str, ...]:
    """Return registered backend names in deterministic sorted order."""
    _ensure_builtin_backends()
    with _LOCK:
        return tuple(sorted(_REGISTRY))


def get_backend(name: str = "numpy") -> ModelBackend:
    """Return a registered backend by name."""
    if not isinstance(name, str) or not name:
        raise ValueError("backend name must be a non-empty string")
    _ensure_builtin_backends()
    with _LOCK:
        try:
            return _REGISTRY[name]
        except KeyError as exc:
            choices = ", ".join(sorted(_REGISTRY))
            raise ValueError(f"unknown backend {name!r}; available: {choices}") from exc


def create_model(*, backend: str = "numpy", **kwargs: Any) -> Any:
    """Create a model through the selected backend."""
    return get_backend(backend).create_model(**kwargs)


__all__ = [
    "BackendCapabilities",
    "ModelBackend",
    "available_backends",
    "create_model",
    "get_backend",
    "register_backend",
]
