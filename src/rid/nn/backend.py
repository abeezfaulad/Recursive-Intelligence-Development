"""Backend contracts and registry for RID's neural-network API."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from threading import RLock
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class BackendCapabilities:
    """Declared backend capabilities; declarations are not benchmarks."""
    devices: tuple[str, ...] = ("cpu",)
    automatic_differentiation: bool = False
    gpu_execution: bool = False
    distributed_execution: bool = False
    mixed_precision: bool = False


@runtime_checkable
class ModelBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    def create_model(self, **kwargs: Any) -> Any: ...


_REGISTRY: dict[str, ModelBackend] = {}
_LOCK = RLock()


def register_backend(backend: ModelBackend, *, replace: bool = False) -> None:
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
        if "numpy" not in _REGISTRY:
            class NumpyBackend:
                name = "numpy"
                capabilities = BackendCapabilities()

                def create_model(self, **kwargs: Any):
                    from .model import RIDModel
                    return RIDModel(**kwargs)
            _REGISTRY["numpy"] = NumpyBackend()
        if "torch" not in _REGISTRY and find_spec("torch") is not None:
            class TorchBackend:
                name = "torch"
                capabilities = BackendCapabilities(
                    devices=("cpu", "cuda"), automatic_differentiation=True,
                    gpu_execution=True,
                )

                def create_model(self, **kwargs: Any):
                    from .torch_backend import RIDTorchModel
                    return RIDTorchModel(**kwargs)
            _REGISTRY["torch"] = TorchBackend()


def available_backends() -> tuple[str, ...]:
    _ensure_builtin_backends()
    with _LOCK:
        return tuple(sorted(_REGISTRY))


def get_backend(name: str = "numpy") -> ModelBackend:
    if not isinstance(name, str) or not name:
        raise ValueError("backend name must be a non-empty string")
    _ensure_builtin_backends()
    with _LOCK:
        try:
            return _REGISTRY[name]
        except KeyError as exc:
            if name == "torch":
                raise ImportError('Install the PyTorch backend with: pip install "ridpy[torch]"') from exc
            choices = ", ".join(sorted(_REGISTRY))
            raise ValueError(f"unknown backend {name!r}; available: {choices}") from exc


def create_model(*, backend: str = "numpy", **kwargs: Any) -> Any:
    """Create a model through the selected backend."""
    return get_backend(backend).create_model(**kwargs)


__all__ = [
    "BackendCapabilities", "ModelBackend", "available_backends",
    "create_model", "get_backend", "register_backend",
]
