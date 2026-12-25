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
        self._update_mode = None

    def _require_update_mode(self, mode: str) -> None:
        if self._update_mode not in (None, mode):
            raise RuntimeError("cannot mix eager and graph-preserving optimizer steps; create a new optimizer")

    def _mark_update_mode(self, mode: str) -> None:
        self._update_mode = mode

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self) -> None:
        raise NotImplementedError

    def _graph_gradients(self, loss):
        """Build graph-preserving gradients for an explicitly unrolled update."""
        from .autograd import grad
        if not isinstance(loss, Tensor) or loss.rank != 0:
            raise ValueError("differentiable optimizer step requires a scalar loss Tensor")
        if loss.engine is not self.parameters[0].tensor.engine:
            raise ValueError("loss and optimizer parameters must share one TensorEngine")
        return grad(
            loss, tuple(parameter.tensor for parameter in self.parameters),
            create_graph=True, retain_graph=True,
        )

    @staticmethod
    def _publish_graph_candidates(parameters, candidates):
        """Validate every update before publishing any parameter replacement."""
        from math import isfinite
        for candidate in candidates:
            if any(not isfinite(float(value)) for value in candidate.to_flat_list()):
                raise FloatingPointError("differentiable optimizer update produced non-finite values")
        for parameter, candidate in zip(parameters, candidates, strict=True):
            parameter._tensor = candidate
            parameter._grad = None
        return tuple(candidates)

    def detach_graph(self) -> None:
        """Truncate unrolled differentiation history while preserving parameter values."""
        for parameter in self.parameters:
            current = parameter.tensor
            parameter._tensor = Tensor.from_flat(
                current.to_flat_list(), current.shape, requires_grad=True,
                engine=current.engine, dtype=current.dtype,
            )
            parameter._grad = None


class SGD(Optimizer):
    """Plain SGD; candidate tensors are fully built before any parameter is replaced."""

    def __init__(self, parameters, learning_rate: float) -> None:
        super().__init__(parameters)
        from math import isfinite
        if type(learning_rate) not in (int, float) or not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        self.learning_rate = float(learning_rate)

    def differentiable_step(self, loss: Tensor) -> tuple[Tensor, ...]:
        """Apply one graph-preserving SGD update from a scalar loss."""
        from .ops import multiply, subtract
        self._require_update_mode("differentiable")
        gradients = self._graph_gradients(loss)
        candidates = []
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            current = parameter.tensor
            rate = Tensor.from_flat(
                [self.learning_rate], (), engine=current.engine, dtype=current.dtype,
            )
            candidates.append(subtract(current, multiply(gradient, rate)))
        published = self._publish_graph_candidates(self.parameters, candidates)
        self._mark_update_mode("differentiable")
        return published

    def step(self) -> None:
        self._require_update_mode("eager")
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
        self._mark_update_mode("eager")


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

    def differentiable_step(self, loss: Tensor) -> tuple[Tensor, ...]:
        """Apply graph-preserving Adam, including differentiable moment state."""
        from .ops import add, divide, multiply, sqrt, subtract
        self._require_update_mode("differentiable")
        gradients = self._graph_gradients(loss)
        next_step = self._step + 1
        next_first = dict(getattr(self, "_graph_first_moment", {}))
        next_second = dict(getattr(self, "_graph_second_moment", {}))
        candidates = []
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            current = parameter.tensor
            key = id(parameter)
            first = next_first.get(key)
            second = next_second.get(key)
            if first is None:
                first = Tensor.from_flat([0.0] * current.numel, current.shape,
                                         engine=current.engine, dtype=current.dtype)
                second = Tensor.from_flat([0.0] * current.numel, current.shape,
                                          engine=current.engine, dtype=current.dtype)
            beta1 = Tensor.from_flat([self.beta1], (), engine=current.engine, dtype=current.dtype)
            beta2 = Tensor.from_flat([self.beta2], (), engine=current.engine, dtype=current.dtype)
            one_minus_beta1 = Tensor.from_flat([1.0 - self.beta1], (), engine=current.engine, dtype=current.dtype)
            one_minus_beta2 = Tensor.from_flat([1.0 - self.beta2], (), engine=current.engine, dtype=current.dtype)
            first = add(multiply(first, beta1), multiply(gradient, one_minus_beta1))
            second = add(multiply(second, beta2),
                         multiply(multiply(gradient, gradient), one_minus_beta2))
            corrected_first = multiply(
                first, Tensor.from_flat([1.0 / (1.0 - self.beta1 ** next_step)], (),
                                        engine=current.engine, dtype=current.dtype),
            )
            corrected_second = multiply(
                second, Tensor.from_flat([1.0 / (1.0 - self.beta2 ** next_step)], (),
                                         engine=current.engine, dtype=current.dtype),
            )
            epsilon = Tensor.from_flat([self.epsilon], (), engine=current.engine, dtype=current.dtype)
            rate = Tensor.from_flat([self.learning_rate], (), engine=current.engine, dtype=current.dtype)
            update = divide(multiply(corrected_first, rate), add(sqrt(corrected_second), epsilon))
            candidates.append(subtract(current, update))
            next_first[key] = first
            next_second[key] = second
        published = self._publish_graph_candidates(self.parameters, candidates)
        self._graph_first_moment = next_first
        self._graph_second_moment = next_second
        self._step = next_step
        self._mark_update_mode("differentiable")
        return published

    def detach_graph(self) -> None:
        super().detach_graph()
        self._graph_first_moment = {
            key: Tensor.from_flat(value.to_flat_list(), value.shape, engine=value.engine, dtype=value.dtype)
            for key, value in getattr(self, "_graph_first_moment", {}).items()
        }
        self._graph_second_moment = {
            key: Tensor.from_flat(value.to_flat_list(), value.shape, engine=value.engine, dtype=value.dtype)
            for key, value in getattr(self, "_graph_second_moment", {}).items()
        }

    def step(self) -> None:
        self._require_update_mode("eager")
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
        self._mark_update_mode("eager")


class AdamW(Adam):
    """Adam with decoupled weight decay and atomic eager updates."""

    def __init__(self, parameters, learning_rate: float = 0.001, *,
                 beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8, weight_decay: float = 0.01) -> None:
        if (type(weight_decay) not in (int, float) or not __import__("math").isfinite(weight_decay)
                or weight_decay < 0):
            raise ValueError("weight_decay must be finite and non-negative")
        super().__init__(parameters, learning_rate, beta1=beta1, beta2=beta2, epsilon=epsilon)
        self.weight_decay = float(weight_decay)

    def differentiable_step(self, loss: Tensor) -> tuple[Tensor, ...]:
        raise NotImplementedError("AdamW currently supports eager updates only")

    def step(self) -> None:
        self._require_update_mode("eager")
        from math import isfinite, sqrt
        next_step = self._step + 1
        next_first = {key: values.copy() for key, values in self._first_moment.items()}
        next_second = {key: values.copy() for key, values in self._second_moment.items()}
        candidates = []
        for parameter in self.parameters:
            current, gradient = parameter.tensor, parameter.grad
            if gradient is None:
                continue
            if gradient.shape != current.shape or gradient.engine is not current.engine:
                raise RuntimeError("parameter gradient metadata is inconsistent")
            first, second = next_first[id(parameter)], next_second[id(parameter)]
            values = []
            for index in range(current.numel):
                g = float(gradient._read_flat(index))
                old = float(current._read_flat(index))
                if not isfinite(g) or not isfinite(old):
                    raise FloatingPointError("AdamW requires finite parameters and gradients")
                first[index] = self.beta1 * first[index] + (1.0 - self.beta1) * g
                second[index] = self.beta2 * second[index] + (1.0 - self.beta2) * g * g
                m_hat = first[index] / (1.0 - self.beta1 ** next_step)
                v_hat = second[index] / (1.0 - self.beta2 ** next_step)
                updated = old * (1.0 - self.learning_rate * self.weight_decay)
                updated -= self.learning_rate * m_hat / (sqrt(v_hat) + self.epsilon)
                if not isfinite(updated):
                    raise FloatingPointError("AdamW update produced a non-finite parameter")
                values.append(updated)
            candidate = Tensor.from_flat(values, current.shape, requires_grad=True,
                                          engine=current.engine, dtype=current.dtype)
            candidates.append((parameter, candidate, gradient))
        if not candidates:
            return
        for parameter, candidate, gradient in candidates:
            parameter._tensor, parameter._grad = candidate, gradient
        self._first_moment, self._second_moment = next_first, next_second
        self._step = next_step
        self._mark_update_mode("eager")


class Adagrad(Optimizer):
    """Native Adagrad with per-parameter accumulators and atomic publication."""

    def __init__(self, parameters, learning_rate: float = 0.01, *,
                 initial_accumulator_value: float = 0.0, epsilon: float = 1e-10) -> None:
        super().__init__(parameters)
        from math import isfinite
        from .dtype import DType
        for name, value in (("learning_rate", learning_rate),
                            ("initial_accumulator_value", initial_accumulator_value),
                            ("epsilon", epsilon)):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if learning_rate <= 0 or initial_accumulator_value < 0 or epsilon <= 0:
            raise ValueError("invalid Adagrad hyperparameters")
        if any(p.tensor.dtype not in (DType.FLOAT32, DType.FLOAT64) for p in self.parameters):
            raise TypeError("Adagrad supports only FLOAT32 and FLOAT64 parameters")
        self.learning_rate = float(learning_rate)
        self.initial_accumulator_value = float(initial_accumulator_value)
        self.epsilon = float(epsilon)
        self._accumulator = {
            id(parameter): [self.initial_accumulator_value] * parameter.tensor.numel
            for parameter in self.parameters
        }

    def differentiable_step(self, loss: Tensor) -> tuple[Tensor, ...]:
        raise NotImplementedError("Adagrad currently supports eager updates only")

    def step(self) -> None:
        self._require_update_mode("eager")
        from math import isfinite, sqrt
        next_accumulator = {key: values.copy() for key, values in self._accumulator.items()}
        candidates = []
        for parameter in self.parameters:
            current, gradient = parameter.tensor, parameter.grad
            if gradient is None:
                continue
            if gradient.shape != current.shape or gradient.engine is not current.engine:
                raise RuntimeError("parameter gradient metadata is inconsistent")
            accumulator = next_accumulator[id(parameter)]
            values = []
            for index in range(current.numel):
                g = float(gradient._read_flat(index))
                old = float(current._read_flat(index))
                if not isfinite(g) or not isfinite(old):
                    raise FloatingPointError("Adagrad requires finite parameters and gradients")
                accumulator[index] += g * g
                updated = old - self.learning_rate * g / (sqrt(accumulator[index]) + self.epsilon)
                if not isfinite(updated) or not isfinite(accumulator[index]):
                    raise FloatingPointError("Adagrad update produced non-finite state")
                values.append(updated)
            candidate = Tensor.from_flat(values, current.shape, requires_grad=True,
                                          engine=current.engine, dtype=current.dtype)
            candidates.append((parameter, candidate, gradient))
        if not candidates:
            return
        for parameter, candidate, gradient in candidates:
            parameter._tensor, parameter._grad = candidate, gradient
        self._accumulator = next_accumulator
        self._mark_update_mode("eager")
