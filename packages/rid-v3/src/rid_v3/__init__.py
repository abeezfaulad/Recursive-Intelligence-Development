"""RID v3 research-stage CPU tensor/autodiff package; not a production runtime."""
from .autograd import backward, gradient, zero_grad
from .ops import add, divide, dot, matmul, mean, multiply, negate, subtract, sum
from .tensor import DType, Tensor

__all__ = [
    "DType", "Tensor", "add", "backward", "divide", "dot", "gradient",
    "matmul", "mean", "multiply", "negate", "subtract", "sum", "zero_grad",
]
