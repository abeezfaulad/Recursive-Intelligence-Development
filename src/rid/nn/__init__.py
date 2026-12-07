"""RID's optional neural-network engine."""
from .backend import (
    BackendCapabilities, ModelBackend, available_backends, create_model,
    get_backend, register_backend,
)
from .model import RIDModel
from .state import LayerState, ModelState, ParameterTensor
from .torch_backend import RIDTorchModel

__all__ = [
    "BackendCapabilities", "LayerState", "ModelBackend", "ModelState", "ParameterTensor", "RIDModel", "RIDTorchModel",
    "available_backends", "create_model", "get_backend", "register_backend",
]
