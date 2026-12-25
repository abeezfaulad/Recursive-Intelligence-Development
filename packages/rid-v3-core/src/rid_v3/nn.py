"""Native RID v3 neural-network primitives built only on RID tensors.

These native CPU layers expose graph-building derivatives where their RID
Tensor formulas support them; accelerator execution remains a separate backend concern.
"""
from __future__ import annotations

import math
import random
from .autograd import record_operation
from .linalg import matmul as batched_matmul
from .ops import add, divide, exp, flatten as tensor_flatten, mean, multiply, subtract, transpose
from .tensor import Tensor, TensorEngine, _Float64Workspace


class Parameter:
    """A replaceable leaf tensor whose gradient is accumulated by RID autograd."""

    __slots__ = ("_tensor", "_grad")

    def __init__(self, tensor: Tensor) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError("Parameter requires a Tensor")
        if tensor.engine is None:
            raise ValueError("Parameter requires a Tensor owned by a TensorEngine")
        from .dtype import DType
        if tensor.dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("Parameter requires a FLOAT32 or FLOAT64 tensor")
        self._grad = None
        self._tensor = Tensor.from_flat(
            tensor.to_flat_list(), tensor.shape, requires_grad=True,
            engine=tensor.engine, dtype=tensor.dtype,
        )

    @property
    def tensor(self) -> Tensor:
        return self._tensor

    @property
    def grad(self) -> Tensor | None:
        current = self._tensor.grad
        return current if current is not None else self._grad

    def zero_grad(self) -> None:
        self._grad = None
        self._tensor.zero_grad()


class Module:
    """Small deterministic module tree with explicit train/eval state."""

    def __init__(self) -> None:
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self) -> tuple[Parameter, ...]:
        found: list[Parameter] = []
        seen: set[int] = set()

        def visit(value) -> None:
            if isinstance(value, Parameter):
                if id(value) not in seen:
                    seen.add(id(value))
                    found.append(value)
            elif isinstance(value, Module):
                for child in vars(value).values():
                    visit(child)
            elif isinstance(value, (tuple, list)):
                for child in value:
                    visit(child)

        for value in vars(self).values():
            visit(value)
        return tuple(found)

    def modules(self) -> tuple[Module, ...]:
        found: list[Module] = []
        seen: set[int] = set()

        def visit(module) -> None:
            if id(module) in seen:
                return
            seen.add(id(module))
            found.append(module)
            for value in vars(module).values():
                if isinstance(value, Module):
                    visit(value)
                elif isinstance(value, (tuple, list)):
                    for child in value:
                        if isinstance(child, Module):
                            visit(child)

        visit(self)
        return tuple(found)

    def train(self, mode: bool = True) -> Module:
        if type(mode) is not bool:
            raise TypeError("training mode must be a boolean")
        for module in self.modules():
            module.training = mode
        return self

    def eval(self) -> Module:
        return self.train(False)

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()


class Linear(Module):
    """Fully-connected affine layer with explicit-seed deterministic init."""

    def __init__(
        self, in_features: int, out_features: int, *,
        engine: TensorEngine, seed: int, bias: bool = True,
    ) -> None:
        super().__init__()
        if type(in_features) is not int or in_features <= 0:
            raise ValueError("in_features must be a positive integer")
        if type(out_features) is not int or out_features <= 0:
            raise ValueError("out_features must be a positive integer")
        if not isinstance(engine, TensorEngine):
            raise TypeError("engine must be a TensorEngine")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        if type(bias) is not bool:
            raise TypeError("bias must be a boolean")
        generator = random.Random(seed)
        bound = 1.0 / math.sqrt(in_features)
        values = [generator.uniform(-bound, bound) for _ in range(out_features * in_features)]
        self.weight = Parameter(engine.tensor(values, (out_features, in_features)))
        self.bias = (
            Parameter(engine.tensor(
                [generator.uniform(-bound, bound) for _ in range(out_features)],
                (out_features,),
            ))
            if bias else None
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("Linear input must be a Tensor")
        if inputs.engine is not self.weight.tensor.engine:
            raise ValueError("Linear input and parameters must share a TensorEngine")
        if inputs.rank < 1 or inputs.shape[-1] != self.weight.tensor.shape[1]:
            raise ValueError("Linear input's final dimension must equal in_features")
        result = batched_matmul(inputs, transpose(self.weight.tensor))
        return add(result, self.bias.tensor) if self.bias is not None else result


def _activation(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} input must be a Tensor")
    if tensor.engine is None:
        raise ValueError(f"{name} requires a TensorEngine-owned tensor")
    from .dtype import DType
    if tensor.dtype not in (DType.FLOAT32, DType.FLOAT64):
        raise TypeError(f"{name} requires a floating-point tensor")
    if name == "relu":
        values = [max(0.0, float(tensor._read_flat(i))) for i in range(tensor.numel)]
        derivative = lambda x: 1.0 if x > 0.0 else 0.0
    else:
        values = [math.tanh(float(tensor._read_flat(i))) for i in range(tensor.numel)]
        derivative = lambda x: 1.0 - math.tanh(x) ** 2
    result = Tensor.from_flat(
        values, tensor.shape, requires_grad=tensor.requires_grad,
        engine=tensor.engine, dtype=tensor.dtype,
    )
    if result.requires_grad:
        def vjp(upstream):
            return (_Float64Workspace.from_values(
                tensor.engine, tensor.numel,
                (upstream[i] * derivative(float(tensor._read_flat(i)))
                 for i in range(tensor.numel)),
            ),)

        def jvp(tangents):
            tangent = tangents[0]
            return _Float64Workspace.from_values(
                tensor.engine, tensor.numel,
                (0.0 if tangent is None else
                 tangent[i] * derivative(float(tensor._read_flat(i)))
                 for i in range(tensor.numel)),
            )

        def differentiable_vjp(upstream):
            if name == "relu":
                mask = Tensor.from_flat(
                    (1.0 if float(tensor._read_flat(i)) > 0.0 else 0.0
                     for i in range(tensor.numel)),
                    tensor.shape, engine=tensor.engine, dtype=tensor.dtype,
                )
                return (multiply(upstream, mask),)
            one = Tensor.from_flat([1.0], (), engine=tensor.engine, dtype=tensor.dtype)
            local_derivative = subtract(one, multiply(result, result))
            return (multiply(upstream, local_derivative),)

        record_operation(
            result, (tensor,), vjp, jvp,
            differentiable_vjp=differentiable_vjp,
            differentiable_jvp=lambda tangents: (
                multiply(
                    Tensor.from_flat(
                        (1.0 if float(tensor._read_flat(i)) > 0.0 else 0.0
                         for i in range(tensor.numel)),
                        tensor.shape, engine=tensor.engine, dtype=tensor.dtype,
                    ),
                    Tensor.from_flat(
                        (0.0 for _ in range(tensor.numel)), tensor.shape,
                        engine=tensor.engine, dtype=tensor.dtype,
                    ) if tangents[0] is None else tangents[0],
                ) if name == "relu" else
                multiply(
                    subtract(
                        Tensor.from_flat([1.0], (), engine=tensor.engine, dtype=tensor.dtype),
                        multiply(result, result),
                    ),
                    Tensor.from_flat(
                        (0.0 for _ in range(tensor.numel)), tensor.shape,
                        engine=tensor.engine, dtype=tensor.dtype,
                    ) if tangents[0] is None else tangents[0],
                )
            ),
        )
    return result


class ReLU(Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return _activation(inputs, "relu")


class Tanh(Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return _activation(inputs, "tanh")


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        if any(not isinstance(layer, Module) for layer in layers):
            raise TypeError("Sequential accepts only Module instances")
        self.layers = tuple(layers)

    def forward(self, inputs: Tensor) -> Tensor:
        result = inputs
        for layer in self.layers:
            result = layer(result)
        return result


class MSELoss(Module):
    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
            raise TypeError("MSELoss inputs must be Tensors")
        if prediction.shape != target.shape:
            raise ValueError("MSELoss inputs must have equal shapes")
        if prediction.engine is not target.engine:
            raise ValueError("MSELoss inputs must share a TensorEngine")
        difference = subtract(prediction, target)
        return mean(multiply(difference, difference))


def mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return MSELoss()(prediction, target)



class Sigmoid(Module):
    """Numerically stable elementwise logistic activation."""
    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.engine is None:
            raise TypeError("Sigmoid requires a TensorEngine-owned Tensor")
        from .dtype import DType
        if inputs.dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("Sigmoid requires a floating-point Tensor")
        values = []
        for index in range(inputs.numel):
            value = float(inputs._read_flat(index))
            if value >= 0.0:
                values.append(1.0 / (1.0 + math.exp(-value)))
            else:
                exponential = math.exp(value)
                values.append(exponential / (1.0 + exponential))
        result = Tensor.from_flat(
            values, inputs.shape, requires_grad=inputs.requires_grad,
            engine=inputs.engine, dtype=inputs.dtype,
        )
        if result.requires_grad:
            def vjp(upstream):
                return (_Float64Workspace.from_values(
                    inputs.engine, inputs.numel,
                    (upstream[i] * values[i] * (1.0 - values[i])
                     for i in range(inputs.numel)),
                ),)
            def jvp(tangents):
                tangent = tangents[0]
                return _Float64Workspace.from_values(
                    inputs.engine, inputs.numel,
                    (0.0 if tangent is None else
                     tangent[i] * values[i] * (1.0 - values[i])
                     for i in range(inputs.numel)),
                )
            def differentiable_vjp(upstream):
                output = result
                one = Tensor.from_flat([1.0], (), engine=inputs.engine, dtype=inputs.dtype)
                return (multiply(upstream, multiply(output, subtract(one, output))),)
            record_operation(
                result, (inputs,), vjp, jvp,
                differentiable_vjp=differentiable_vjp,
            )
        return result


class LeakyReLU(Module):
    """Leaky rectifier with a configurable non-negative negative-side slope."""
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        if type(negative_slope) not in (int, float) or not math.isfinite(negative_slope) or negative_slope < 0:
            raise ValueError("negative_slope must be finite and non-negative")
        self.negative_slope = float(negative_slope)

    def forward(self, inputs: Tensor) -> Tensor:
        positive = _activation(inputs, "relu")
        scaled = multiply(inputs, Tensor.from_flat(
            [self.negative_slope], (), engine=inputs.engine, dtype=inputs.dtype,
        ))
        correction = multiply(positive, Tensor.from_flat(
            [1.0 - self.negative_slope], (), engine=inputs.engine, dtype=inputs.dtype,
        ))
        return add(scaled, correction)


class GELU(Module):
    """Gaussian Error Linear Unit using the standard tanh approximation."""
    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.engine is None:
            raise TypeError("GELU requires a TensorEngine-owned Tensor")
        from .dtype import DType
        if inputs.dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("GELU requires a floating-point Tensor")
        cubic = multiply(multiply(inputs, inputs), inputs)
        inner = add(inputs, multiply(
            cubic, Tensor.from_flat([0.044715], (), engine=inputs.engine, dtype=inputs.dtype),
        ))
        scaled = multiply(
            inner, Tensor.from_flat([math.sqrt(2.0 / math.pi)], (), engine=inputs.engine, dtype=inputs.dtype),
        )
        activated = Tanh()(scaled)
        one = Tensor.from_flat([1.0], (), engine=inputs.engine, dtype=inputs.dtype)
        half = Tensor.from_flat([0.5], (), engine=inputs.engine, dtype=inputs.dtype)
        return multiply(multiply(inputs, half), add(one, activated))


class Flatten(Module):
    """Flatten an inclusive range of tensor dimensions."""
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        if type(start_dim) is not int or type(end_dim) is not int:
            raise TypeError("flatten dimensions must be integers")
        self.start_dim, self.end_dim = start_dim, end_dim

    def forward(self, inputs: Tensor) -> Tensor:
        return tensor_flatten(inputs, self.start_dim, self.end_dim)


__all__ = (
    "Parameter", "Module", "Linear", "ReLU", "Tanh", "Sigmoid",
    "LeakyReLU", "GELU", "Flatten", "Sequential", "MSELoss", "mse_loss",
)
