"""Native RID v3 optimizers with validate-before-publish parameter updates."""
from __future__ import annotations

from .nn import Parameter
from .tensor import Tensor


class Optimizer:
    def __init__(self, parameters) -> None:
        values = tuple(parameters)
        if not values or any(not isinstance(item, Parameter) for item in values):
            raise ValueError("optimizer requires a non-empty iterable of Parameters")
        if len({id(item) for item in values}) != len(values):
            raise ValueError("optimizer parameters must be unique")
        engines = {id(item.tensor.engine) for item in values}
        if len(engines) != 1:
            raise ValueError("all optimizer parameters must share one TensorEngine")
        self.parameters = values

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Plain SGD; candidate tensors are fully built before any parameter is replaced."""

    def __init__(self, parameters, learning_rate: float) -> None:
        super().__init__(parameters)
        if type(learning_rate) not in (int, float) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive number")
        self.learning_rate = float(learning_rate)

    def step(self) -> None:
        candidates: list[tuple[Parameter, Tensor]] = []
        for parameter in self.parameters:
            current = parameter.tensor
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.shape != current.shape or gradient.engine is not current.engine:
                raise RuntimeError("parameter gradient metadata is inconsistent")
            values = [
                float(current._read_flat(i)) - self.learning_rate * float(gradient._read_flat(i))
                for i in range(current.numel)
            ]
            candidate = Tensor.from_flat(
                values, current.shape, requires_grad=True,
                engine=current.engine, dtype=current.dtype,
            )
            candidates.append((parameter, candidate))
        # No parameter is changed until every allocation and validation succeeds.
        for parameter, candidate in candidates:
            parameter._tensor = candidate
