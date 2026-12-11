"""A small trainable multilayer perceptron for RID experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class RIDModel:
    """Fully-connected neural network for classification or regression.

    This NumPy reference backend uses mini-batch SGD and explicit
    backpropagation. It is intended for transparent CPU experiments.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (64, 32),
        *,
        task: str = "classification",
        seed: int = 0,
    ) -> None:
        if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if not isinstance(output_dim, int) or isinstance(output_dim, bool) or output_dim < 1:
            raise ValueError("output_dim must be a positive integer")
        if task not in {"classification", "regression"}:
            raise ValueError("task must be 'classification' or 'regression'")
        if task == "classification" and output_dim < 2:
            raise ValueError("classification requires output_dim >= 2")
        dims = tuple(hidden_dims)
        if any(not isinstance(width, int) or isinstance(width, bool) or width < 1 for width in dims):
            raise ValueError("hidden_dims must contain positive integers")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = dims
        self.task = task
        self.seed = int(seed)
        self._np = self._numpy()
        self._rng = self._np.random.default_rng(self.seed)
        layer_dims = (input_dim, *dims, output_dim)
        self.weights = []
        self.biases = []
        for index, (fan_in, fan_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            scale = (2.0 / fan_in) ** 0.5 if index < len(layer_dims) - 2 else (1.0 / fan_in) ** 0.5
            self.weights.append(self._rng.normal(0.0, scale, (fan_in, fan_out)))
            self.biases.append(self._np.zeros((1, fan_out), dtype=self._np.float64))
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _numpy():
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Install the optional backend with: pip install "ridpy[nn]"') from exc
        return np

    def _validate_X(self, X: Any):
        X = self._np.asarray(X, dtype=self._np.float64)
        if X.ndim != 2 or X.shape[1] != self.input_dim:
            raise ValueError(f"X must have shape (n_samples, {self.input_dim})")
        if X.shape[0] == 0 or not self._np.isfinite(X).all():
            raise ValueError("X must be non-empty and contain only finite values")
        return X

    def _forward(self, X):
        activations = [X]
        preactivations = []
        current = X
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = current @ weight + bias
            preactivations.append(z)
            current = self._np.maximum(z, 0.0) if index < len(self.weights) - 1 else z
            activations.append(current)
        return activations, preactivations

    def _loss_and_gradient(self, X, y):
        np = self._np
        activations, preactivations = self._forward(X)
        logits = activations[-1]
        if self.task == "classification":
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            probabilities = exp / exp.sum(axis=1, keepdims=True)
            loss = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1.0)).mean()
            delta = probabilities.copy()
            delta[np.arange(len(y)), y] -= 1.0
            delta /= len(y)
        else:
            residual = logits - y
            loss = float(np.mean(residual ** 2))
            delta = (2.0 / residual.size) * residual

        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        for index in range(len(self.weights) - 1, -1, -1):
            grad_w[index] = activations[index].T @ delta
            grad_b[index] = delta.sum(axis=0, keepdims=True)
            if index > 0:
                delta = (delta @ self.weights[index].T) * (preactivations[index - 1] > 0.0)
        return float(loss), grad_w, grad_b

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        shuffle: bool = True,
    ) -> list[dict[str, float]]:
        """Train the network and return per-epoch loss/metric records."""
        np = self._np
        X = self._validate_X(X)
        y = np.asarray(y)
        if self.task == "classification":
            if y.ndim != 1 or len(y) != len(X) or not np.issubdtype(y.dtype, np.integer):
                raise ValueError("classification y must be a 1D integer-label array")
            y = y.astype(np.int64, copy=False)
            if (y < 0).any() or (y >= self.output_dim).any():
                raise ValueError("classification labels must be in [0, output_dim)")
        else:
            if y.ndim == 1 and self.output_dim == 1:
                y = y.reshape(-1, 1)
            if y.shape != (len(X), self.output_dim):
                raise ValueError(f"regression y must have shape (n_samples, {self.output_dim})")
            y = y.astype(np.float64, copy=False)
            if not np.isfinite(y).all():
                raise ValueError("y must contain only finite values")
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive")

        self.history = []
        for epoch in range(epochs):
            order = self._rng.permutation(len(X)) if shuffle else np.arange(len(X))
            for start in range(0, len(X), batch_size):
                indices = order[start : start + batch_size]
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    loss, grad_w, grad_b = self._loss_and_gradient(
                        X[indices], y[indices]
                    )
                if not np.isfinite(loss) or any(
                    not np.isfinite(gradient).all()
                    for gradient in (*grad_w, *grad_b)
                ):
                    raise FloatingPointError(
                        "non-finite loss or gradient; batch update was not applied"
                    )
                with np.errstate(over="ignore", invalid="ignore"):
                    next_weights = [
                        weight - learning_rate * gradient
                        for weight, gradient in zip(self.weights, grad_w)
                    ]
                    next_biases = [
                        bias - learning_rate * gradient
                        for bias, gradient in zip(self.biases, grad_b)
                    ]
                if any(
                    not np.isfinite(parameter).all()
                    for parameter in (*next_weights, *next_biases)
                ):
                    raise FloatingPointError(
                        "non-finite parameter update; batch update was not applied"
                    )
                # Commit the batch only after every candidate parameter is valid.
                self.weights = next_weights
                self.biases = next_biases
            record = self.evaluate(X, y)
            record["epoch"] = float(epoch + 1)
            self.history.append(record)
        return [dict(item) for item in self.history]

    def predict_proba(self, X: Any):
        """Return class probabilities for a classification model."""
        if self.task != "classification":
            raise RuntimeError("predict_proba is available only for classification")
        logits = self._forward(self._validate_X(X))[0][-1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = self._np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: Any):
        """Return class IDs or regression predictions."""
        X = self._validate_X(X)
        if self.task == "classification":
            return self.predict_proba(X).argmax(axis=1)
        return self._forward(X)[0][-1]

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        """Evaluate loss and accuracy (classification) or MSE (regression)."""
        np = self._np
        X = self._validate_X(X)
        y = np.asarray(y)
        logits = self._forward(X)[0][-1]
        if self.task == "classification":
            if y.ndim != 1 or len(y) != len(X) or not np.issubdtype(y.dtype, np.integer):
                raise ValueError("classification y must be a 1D integer-label array")
            y = y.astype(np.int64, copy=False)
            if (y < 0).any() or (y >= self.output_dim).any():
                raise ValueError("classification labels must be in [0, output_dim)")
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            probabilities = exp / exp.sum(axis=1, keepdims=True)
            loss = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1.0)).mean()
            return {"loss": float(loss), "accuracy": float((logits.argmax(axis=1) == y).mean())}
        if y.ndim == 1 and self.output_dim == 1:
            y = y.reshape(-1, 1)
        if y.shape != logits.shape:
            raise ValueError("regression target shape does not match model output")
        y = y.astype(np.float64, copy=False)
        if not np.isfinite(y).all():
            raise ValueError("y must contain only finite values")
        mse = float(np.mean((logits - y) ** 2))
        return {"loss": mse, "mse": mse}

    def export_state(self):
        """Export parameters in RID's backend-independent model-state format."""
        from .state import LayerState, ModelState, ParameterTensor

        layers = []
        for weight, bias in zip(self.weights, self.biases):
            layers.append(LayerState(
                weight=ParameterTensor(
                    shape=tuple(weight.shape), dtype=str(weight.dtype),
                    data=weight.tobytes(order="C"),
                ),
                bias=ParameterTensor(
                    shape=tuple(bias.shape), dtype=str(bias.dtype),
                    data=bias.tobytes(order="C"),
                ),
            ))
        return ModelState(
            input_dim=self.input_dim, output_dim=self.output_dim,
            hidden_dims=self.hidden_dims, task=self.task, layers=tuple(layers),
        )

    def load_state(self, state) -> None:
        """Load a compatible portable state, validating all layers first."""
        from .state import ModelState

        if not isinstance(state, ModelState):
            raise TypeError("state must be a ModelState")
        architecture = (self.input_dim, self.output_dim, self.hidden_dims, self.task)
        incoming = (state.input_dim, state.output_dim, state.hidden_dims, state.task)
        if architecture != incoming:
            raise ValueError("model-state architecture does not match this model")
        replacements = []
        for layer in state.layers:
            weight = self._np.frombuffer(layer.weight.data, dtype=layer.weight.dtype)
            bias = self._np.frombuffer(layer.bias.data, dtype=layer.bias.dtype)
            weight = weight.reshape(layer.weight.shape)
            bias = bias.reshape(layer.bias.shape)
            if not self._np.isfinite(weight).all() or not self._np.isfinite(bias).all():
                raise ValueError("model-state parameters must contain only finite values")
            replacements.append((
                weight.astype(self._np.float64, copy=True),
                bias.astype(self._np.float64, copy=True),
            ))
        # Mutate only after every tensor has passed validation.
        self.weights = [pair[0] for pair in replacements]
        self.biases = [pair[1] for pair in replacements]

    def save(self, path: str | Path) -> None:
        """Save architecture and parameters to a NumPy archive without pickle."""
        config = {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_dims": list(self.hidden_dims),
            "task": self.task,
            "seed": self.seed,
        }
        with Path(path).open("wb") as stream:
            self._np.savez_compressed(
                stream,
                config=self._np.asarray(json.dumps(config)),
                **{f"weight_{i}": value for i, value in enumerate(self.weights)},
                **{f"bias_{i}": value for i, value in enumerate(self.biases)},
            )

    @classmethod
    def load(cls, path: str | Path) -> "RIDModel":
        """Load a model archive created by save(), with pickle disabled."""
        np = cls._numpy()
        with np.load(Path(path), allow_pickle=False) as archive:
            config = json.loads(str(archive["config"].item()))
            model = cls(**config)
            for index in range(len(model.weights)):
                weight = archive[f"weight_{index}"]
                bias = archive[f"bias_{index}"]
                if weight.shape != model.weights[index].shape or bias.shape != model.biases[index].shape:
                    raise ValueError("model archive parameter shape mismatch")
                if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                    raise ValueError("model archive parameters must contain only finite values")
                model.weights[index] = weight.copy()
                model.biases[index] = bias.copy()
        return model
