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
        from math import isfinite
        if type(learning_rate) not in (int, float) or not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        self.learning_rate = float(learning_rate)

    def step(self) -> None:
        candidates: list[tuple[Parameter, Tensor, Tensor]] = []
        for parameter in self.parameters:
            current = parameter.tensor
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.shape != current.shape or gradient.engine is not current.engine:
                raise RuntimeError("parameter gradient metadata is inconsistent")
            from math import isfinite
            values = []
            for index in range(current.numel):
                grad_value = float(gradient._read_flat(index))
                if not isfinite(grad_value):
                    raise FloatingPointError("SGD requires finite gradients")
                updated = float(current._read_flat(index)) - self.learning_rate * grad_value
                if not isfinite(updated):
                    raise FloatingPointError("SGD update produced a non-finite parameter")
                values.append(updated)
            candidate = Tensor.from_flat(
                values, current.shape, requires_grad=True,
                engine=current.engine, dtype=current.dtype,
            )
            candidates.append((parameter, candidate, gradient))
        # No parameter is changed until every allocation and validation succeeds.
        for parameter, candidate, gradient in candidates:
            parameter._tensor = candidate
            parameter._grad = gradient


class Adam(Optimizer):
    """Adam with per-parameter state and validate-before-publish updates."""

    def __init__(
        self, parameters, learning_rate: float = 0.001, *,
        beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8,
    ) -> None:
        super().__init__(parameters)
        from .dtype import DType
        if type(learning_rate) not in (int, float) or not 0.0 < learning_rate < float("inf"):
            raise ValueError("learning_rate must be a positive finite number")
        if type(beta1) not in (int, float) or not 0.0 < beta1 < 1.0:
            raise ValueError("beta1 must be between zero and one")
        if type(beta2) not in (int, float) or not 0.0 < beta2 < 1.0:
            raise ValueError("beta2 must be between zero and one")
        if type(epsilon) not in (int, float) or not 0.0 < epsilon < float("inf"):
            raise ValueError("epsilon must be a positive finite number")
        if any(parameter.tensor.dtype not in (DType.FLOAT32, DType.FLOAT64)
               for parameter in self.parameters):
            raise TypeError("Adam supports only FLOAT32 and FLOAT64 parameters")
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self._step = 0
        self._first_moment = {
            id(parameter): [0.0] * parameter.tensor.numel
            for parameter in self.parameters
        }
        self._second_moment = {
            id(parameter): [0.0] * parameter.tensor.numel
            for parameter in self.parameters
        }

    @property
    def step_count(self) -> int:
        return self._step

    def step(self) -> None:
        from math import isfinite, sqrt

        next_step = self._step + 1
        next_first = {key: values.copy() for key, values in self._first_moment.items()}
        next_second = {key: values.copy() for key, values in self._second_moment.items()}
        candidates = []
        for parameter in self.parameters:
            current = parameter.tensor
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.shape != current.shape or gradient.engine is not current.engine:
                raise RuntimeError("parameter gradient metadata is inconsistent")
            key = id(parameter)
            first = next_first[key]
            second = next_second[key]
            values = []
            for index in range(current.numel):
                g = float(gradient._read_flat(index))
                if not isfinite(g):
                    raise FloatingPointError("Adam requires finite gradients")
                first[index] = self.beta1 * first[index] + (1.0 - self.beta1) * g
                second[index] = self.beta2 * second[index] + (1.0 - self.beta2) * g * g
                corrected_first = first[index] / (1.0 - self.beta1 ** next_step)
                corrected_second = second[index] / (1.0 - self.beta2 ** next_step)
                updated = (
                    float(current._read_flat(index))
                    - self.learning_rate * corrected_first
                    / (sqrt(corrected_second) + self.epsilon)
                )
                if not isfinite(updated):
                    raise FloatingPointError("Adam update produced a non-finite parameter")
                values.append(updated)
            candidate = Tensor.from_flat(
                values, current.shape, requires_grad=True,
                engine=current.engine, dtype=current.dtype,
            )
            candidates.append((parameter, candidate, gradient))

        if not candidates:
            return
        # Publish parameters and optimizer state only after all candidates exist.
        for parameter, candidate, gradient in candidates:
            parameter._tensor = candidate
            parameter._grad = gradient
        self._first_moment = next_first
        self._second_moment = next_second
        self._step = next_step
