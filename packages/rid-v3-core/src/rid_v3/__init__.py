"""RID v3 research tensor API.

This package facade exposes the currently implemented CPU tensor prototype.
It is not part of the RIDPy distribution and carries no stable compatibility
guarantee yet. See docs/rid-v3/TENSOR_API_CONTRACT.md for the API contract.
"""

from .dtype import DType
from .memory import AllocationCategory, MemoryBudget, Reservation
from .tensor import Tensor, TensorEngine
from .ops import (
    add,
    broadcast_to,
    broadcast_to_view,
    divide,
    dot,
    exp,
    flatten,
    gather,
    log,
    matmul,
    mean,
    multiply,
    negate,
    permute,
    permute_view,
    reshape,
    slice_tensor,
    slice_view,
    squeeze,
    sqrt,
    subtract,
    sum,
    transpose,
    unsqueeze,
)
from .linalg import matmul as batched_matmul
from .distributed import SynchronousDataParallelTrainer, SynchronousGradientReducer
from .process_training import ProcessBackedSynchronousTrainer
from .distributed_checkpoint import load_distributed_checkpoint, save_distributed_checkpoint
from .governance import CandidatePromotionGate, GovernanceLedger, MetricComparison, PromotionPolicy
from .candidate_lifecycle import CandidateTrainingLifecycle
from rid_v3.autograd import jvp
from .serialization import (
    SerializationError,
    UnsupportedFormatError,
    deserialize_tensor,
    serialize_tensor,
)

__all__ = (
    "DType",
    "SynchronousGradientReducer",
    "SynchronousDataParallelTrainer",
    "ProcessBackedSynchronousTrainer",
    "save_distributed_checkpoint",
    "load_distributed_checkpoint",
    "MetricComparison",
    "PromotionPolicy",
    "CandidatePromotionGate",
    "GovernanceLedger",
    "CandidateTrainingLifecycle",
    "AllocationCategory",
    "MemoryBudget",
    "Reservation",
    "Tensor",
    "TensorEngine",
    "add",
    "subtract",
    "multiply",
    "divide",
    "negate",
    "exp",
    "log",
    "sqrt",
    "sum",
    "mean",
    "dot",
    "matmul",
    "batched_matmul",
    "reshape",
    "flatten",
    "permute",
    "transpose",
    "squeeze",
    "unsqueeze",
    "broadcast_to",
    "slice_tensor",
    "gather",
    "permute_view",
    "slice_view",
    "broadcast_to_view",
    "jvp",
    "serialize_tensor",
    "deserialize_tensor",
    "SerializationError",
    "UnsupportedFormatError",
)
