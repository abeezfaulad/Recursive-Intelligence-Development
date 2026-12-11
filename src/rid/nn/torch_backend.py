"""Optional PyTorch implementation of RID's common model interface."""
from __future__ import annotations

from pathlib import Path
from typing import Any


class RIDTorchModel:
    """PyTorch MLP implementing the RIDModel training/prediction interface."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (64, 32),
        *,
        task: str = "classification",
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        torch = self._torch()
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
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not isinstance(device, str) or not (device == "cpu" or device == "cuda" or device.startswith("cuda:")):
            raise ValueError("device must be 'auto', 'cpu', 'cuda', or a CUDA device such as 'cuda:0'")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
        self.input_dim, self.output_dim = input_dim, output_dim
        self.hidden_dims, self.task, self.seed, self.device = dims, task, int(seed), device
        # Isolate initialization from the caller's CPU and (when selected) CUDA RNG states.
        # torch.manual_seed seeds CPU and CUDA generators; preserve every CUDA
        # generator even when this model itself is placed on the CPU.
        rng_devices = list(range(torch.cuda.device_count()))
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(self.seed)
            layers = []
            previous = input_dim
            for width in dims:
                layers.extend((torch.nn.Linear(previous, width), torch.nn.ReLU()))
                previous = width
            layers.append(torch.nn.Linear(previous, output_dim))
            self.network = torch.nn.Sequential(*layers).to(device)
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Install the PyTorch backend with: pip install "ridpy[torch]"') from exc
        return torch

    def _inputs(self, X: Any):
        torch = self._torch()
        x = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        if x.ndim != 2 or x.shape[1] != self.input_dim or x.shape[0] == 0:
            raise ValueError(f"X must have shape (n_samples, {self.input_dim}) and be non-empty")
        if not torch.isfinite(x).all():
            raise ValueError("X must contain only finite values")
        return x

    def _targets(self, y: Any, n: int):
        torch = self._torch()
        if self.task == "classification":
            target = torch.as_tensor(y, device=self.device)
            if target.ndim != 1 or len(target) != n or target.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
            ):
                raise ValueError("classification y must be a 1D integer-label array")
            target = target.to(dtype=torch.long)
            if torch.any(target < 0) or torch.any(target >= self.output_dim):
                raise ValueError("classification labels must be in [0, output_dim)")
            return target
        target = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        if target.ndim == 1 and self.output_dim == 1:
            target = target.reshape(-1, 1)
        if tuple(target.shape) != (n, self.output_dim):
            raise ValueError(f"regression y must have shape (n_samples, {self.output_dim})")
        if not torch.isfinite(target).all():
            raise ValueError("y must contain only finite values")
        return target

    def fit(
        self, X: Any, y: Any, *, epochs: int = 100, batch_size: int = 32,
        learning_rate: float = 0.01, shuffle: bool = True,
    ) -> list[dict[str, float]]:
        torch = self._torch()
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if learning_rate <= 0 or not torch.isfinite(torch.tensor(float(learning_rate))):
            raise ValueError("learning_rate must be finite and positive")
        x = self._inputs(X)
        target = self._targets(y, len(x))
        dataset = torch.utils.data.TensorDataset(x, target)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
        )
        optimizer = torch.optim.SGD(self.network.parameters(), lr=learning_rate)
        criterion = (
            torch.nn.CrossEntropyLoss()
            if self.task == "classification"
            else torch.nn.MSELoss()
        )
        self.history = []
        for epoch in range(epochs):
            self.network.train()
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.network(batch_x), batch_y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "non-finite loss; batch update was not applied"
                    )
                loss.backward()
                parameters = list(self.network.parameters())
                with torch.no_grad():
                    for parameter in parameters:
                        if parameter.grad is None:
                            continue
                        if not torch.isfinite(parameter.grad).all():
                            raise FloatingPointError(
                                "non-finite gradient; batch update was not applied"
                            )
                        candidate = parameter - learning_rate * parameter.grad
                        if not torch.isfinite(candidate).all():
                            raise FloatingPointError(
                                "non-finite parameter update; batch update was not applied"
                            )
                optimizer.step()
            record = self.evaluate(x, target)
            record["epoch"] = float(epoch + 1)
            self.history.append(record)
        return [dict(item) for item in self.history]

    def predict_proba(self, X: Any):
        if self.task != "classification":
            raise RuntimeError("predict_proba is available only for classification")
        torch = self._torch()
        self.network.eval()
        with torch.no_grad():
            return torch.softmax(self.network(self._inputs(X)), dim=1).cpu().numpy()

    def predict(self, X: Any):
        if self.task == "classification":
            return self.predict_proba(X).argmax(axis=1)
        torch = self._torch()
        self.network.eval()
        with torch.no_grad():
            return self.network(self._inputs(X)).cpu().numpy()

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        torch = self._torch()
        x = self._inputs(X)
        target = self._targets(y, len(x))
        self.network.eval()
        with torch.no_grad():
            output = self.network(x)
            if self.task == "classification":
                loss = torch.nn.functional.cross_entropy(output, target).item()
                accuracy = (output.argmax(dim=1) == target).float().mean().item()
                return {"loss": float(loss), "accuracy": float(accuracy)}
            mse = torch.mean((output - target) ** 2).item()
            return {"loss": float(mse), "mse": float(mse)}

    def export_state(self):
        """Export dense parameters in RID's canonical (in, out) layout."""
        from .state import LayerState, ModelState, ParameterTensor

        torch = self._torch()
        linear_layers = [layer for layer in self.network if isinstance(layer, torch.nn.Linear)]
        layers = []
        for layer in linear_layers:
            weight = layer.weight.detach().cpu().T.contiguous().numpy()
            bias = layer.bias.detach().cpu().reshape(1, -1).contiguous().numpy()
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
        """Load a compatible portable state without partially mutating on errors."""
        from .state import ModelState

        if not isinstance(state, ModelState):
            raise TypeError("state must be a ModelState")
        architecture = (self.input_dim, self.output_dim, self.hidden_dims, self.task)
        incoming = (state.input_dim, state.output_dim, state.hidden_dims, state.task)
        if architecture != incoming:
            raise ValueError("model-state architecture does not match this model")
        import numpy as np

        torch = self._torch()
        linear_layers = [layer for layer in self.network if isinstance(layer, torch.nn.Linear)]
        prepared = []
        for layer, saved in zip(linear_layers, state.layers):
            weight_np = np.frombuffer(
                saved.weight.data, dtype=saved.weight.dtype
            ).reshape(saved.weight.shape).copy()
            bias_np = np.frombuffer(
                saved.bias.data, dtype=saved.bias.dtype
            ).reshape(saved.bias.shape).reshape(-1).copy()
            if not np.isfinite(weight_np).all() or not np.isfinite(bias_np).all():
                raise ValueError("model-state parameters must contain only finite values")
            weight = torch.as_tensor(weight_np.T.copy(), dtype=layer.weight.dtype, device=self.device)
            bias = torch.as_tensor(bias_np, dtype=layer.bias.dtype, device=self.device)
            if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
                raise ValueError("model-state parameters are not finite in the target dtype")
            if tuple(weight.shape) != tuple(layer.weight.shape) or tuple(bias.shape) != tuple(layer.bias.shape):
                raise ValueError("model-state parameter shape does not match this model")
            prepared.append((weight, bias))
        with torch.no_grad():
            for layer, (weight, bias) in zip(linear_layers, prepared):
                layer.weight.copy_(weight)
                layer.bias.copy_(bias)

    def save(self, path: str | Path) -> None:
        torch = self._torch()
        config = {
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "hidden_dims": list(self.hidden_dims), "task": self.task,
            "seed": self.seed, "device": "cpu",
        }
        torch.save(
            {"config": config, "state_dict": {
                key: value.detach().cpu() for key, value in self.network.state_dict().items()
            }},
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str = "auto") -> "RIDTorchModel":
        torch = cls._torch()
        # PyTorch >=2.2 is required by the optional extra; keep restricted
        # deserialization enabled rather than falling back to pickle loading.
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
            raise ValueError("model checkpoint must contain a configuration mapping")
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("model checkpoint must contain a state_dict mapping")
        for name, value in state_dict.items():
            if not torch.is_tensor(value) or not torch.isfinite(value).all():
                raise ValueError(
                    f"model checkpoint parameter {name!r} must be a finite tensor"
                )
        model = cls(**{**payload["config"], "device": device})
        model.network.load_state_dict(state_dict, strict=True)
        return model


__all__ = ["RIDTorchModel"]
