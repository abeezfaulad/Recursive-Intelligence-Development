"""Optional hardware backends for RID v3.

Backend implementations are loaded lazily and never imported by the CPU tensor
path. Importing a backend class does not initialize or require its hardware.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = ("CudaBackend", "CudaUnavailableError")


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .cuda import CudaBackend, CudaUnavailableError

        return {
            "CudaBackend": CudaBackend,
            "CudaUnavailableError": CudaUnavailableError,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
