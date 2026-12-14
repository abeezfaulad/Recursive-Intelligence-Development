"""RID v3 research-stage CPU tensor, memory-budget, and first-order autodiff API."""
from .autograd import backward, gradient, zero_grad
from .memory import AllocationCategory, MemoryBudget, Reservation
from .ops import add, divide, dot, matmul, mean, multiply, negate, subtract, sum
from .tensor import DType, Tensor, TensorEngine

__all__ = [
    "AllocationCategory", "DType", "MemoryBudget", "Reservation", "Tensor",
    "TensorEngine", "add", "backward", "divide", "dot", "gradient", "matmul",
    "mean", "multiply", "negate", "subtract", "sum", "zero_grad",
]
