"""RID's optional neural-network engine."""
from .backend import (
    BackendCapabilities, ModelBackend, available_backends, create_model,
    get_backend, register_backend,
)
from .model import RIDModel
from .state import LayerState, ModelState, ParameterTensor
from .torch_backend import RIDTorchModel
from .flis import StateIntervention, StateLossEvaluator, compute_state_flis

__all__ = [
    "BackendCapabilities", "LayerState", "ModelBackend", "ModelState", "ParameterTensor", "RIDModel", "RIDTorchModel",
    "StateIntervention", "StateLossEvaluator", "available_backends", "compute_state_flis", "create_model", "get_backend", "register_backend",
]
