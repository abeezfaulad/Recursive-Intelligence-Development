"""Optional PyTorch set/interaction scorer for RID candidate interventions.

This is a learned proposal scorer, not a proof of transfer or safety.
Training labels must come from training episodes only.
"""
from __future__ import annotations
from typing import Any

class RIDInteractionNet:
    """DeepSets-style scorer predicting utility mean and learned variance."""
    def __init__(self, feature_dim: int, *, hidden_dim: int = 128,
                 context_dim: int = 64, seed: int = 0, device: str = "auto"):
        torch = self._torch()
        if feature_dim < 1 or hidden_dim < 8 or context_dim < 4:
            raise ValueError("invalid network dimensions")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.torch, self.feature_dim = torch, int(feature_dim)
        self.hidden_dim, self.context_dim = int(hidden_dim), int(context_dim)
        self.seed, self.device = int(seed), device
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(feature_dim, hidden_dim), torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(), torch.nn.Linear(hidden_dim, context_dim), torch.nn.GELU())
            self.context = torch.nn.Sequential(
                torch.nn.Linear(context_dim * 2, context_dim), torch.nn.GELU(),
                torch.nn.Linear(context_dim, context_dim), torch.nn.GELU())
            self.head = torch.nn.Sequential(
                torch.nn.Linear(context_dim * 2, hidden_dim), torch.nn.GELU(),
                torch.nn.Dropout(0.1), torch.nn.Linear(hidden_dim, 2))
        self.encoder.to(device); self.context.to(device); self.head.to(device)
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError as exc:
            raise ImportError('Install PyTorch support with: pip install "ridpy[torch]"') from exc
        return torch

    def _forward(self, features: Any):
        torch = self.torch
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != self.feature_dim:
            raise ValueError("features must have shape (batch, actions, feature_dim)")
        if not torch.isfinite(x).all():
            raise ValueError("features must be finite")
        encoded = self.encoder(x)
        pooled = torch.cat((encoded.mean(dim=1), encoded.max(dim=1).values), dim=-1)
        context = self.context(pooled).unsqueeze(1).expand(-1, encoded.shape[1], -1)
        output = self.head(torch.cat((encoded, context), dim=-1))
        return output[..., 0], output[..., 1].clamp(-8.0, 5.0)

    def fit(self, features: Any, utility_targets: Any, *, epochs: int = 100,
            batch_size: int = 64, learning_rate: float = 1e-3,
            weight_decay: float = 1e-4, validation: tuple[Any, Any] | None = None,
            patience: int = 15):
        torch = self.torch
        if epochs < 1 or batch_size < 1 or learning_rate <= 0 or patience < 1:
            raise ValueError("invalid training configuration")
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(utility_targets, dtype=torch.float32, device=self.device)
        if x.ndim != 3 or x.shape[2] != self.feature_dim or y.shape != x.shape[:2]:
            raise ValueError("targets must have shape (batch, actions)")
        if len(x) < 2 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("training data must contain at least two finite episodes")
        val = None
        if validation is not None:
            vx = torch.as_tensor(validation[0], dtype=torch.float32, device=self.device)
            vy = torch.as_tensor(validation[1], dtype=torch.float32, device=self.device)
            if vx.ndim != 3 or vx.shape[2] != self.feature_dim or vy.shape != vx.shape[:2]:
                raise ValueError("invalid validation tensor shapes")
            if not torch.isfinite(vx).all() or not torch.isfinite(vy).all():
                raise ValueError("validation data must be finite")
            val = (vx, vy)
        params = list(self.encoder.parameters()) + list(self.context.parameters()) + list(self.head.parameters())
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
        generator = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        best, best_state, stale = float("inf"), None, 0
        self.history = []
        for epoch in range(epochs):
            self.encoder.train(); self.context.train(); self.head.train()
            order = torch.randperm(len(x), generator=generator).tolist()
            losses = []
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                mean, logvar = self._forward(x[idx])
                loss = (0.5 * (logvar + (mean - y[idx]).square() * torch.exp(-logvar))).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite Gaussian NLL")
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0); optimizer.step()
                losses.append(float(loss.detach().cpu()))
            train_loss = sum(losses) / len(losses)
            if val is None:
                val_loss = train_loss
            else:
                self.encoder.eval(); self.context.eval(); self.head.eval()
                with torch.no_grad():
                    vm, vl = self._forward(val[0])
                    val_loss = float((0.5 * (vl + (vm - val[1]).square() * torch.exp(-vl))).mean().cpu())
            self.history.append({"epoch": float(epoch + 1), "train_nll": train_loss, "validation_nll": val_loss})
            if val_loss < best:
                best, stale = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            else:
                stale += 1
                if stale >= patience: break
        if best_state is not None: self.load_state_dict(best_state)
        return [dict(row) for row in self.history]

    def state_dict(self):
        return {**{f"encoder.{k}": v for k, v in self.encoder.state_dict().items()},
                **{f"context.{k}": v for k, v in self.context.state_dict().items()},
                **{f"head.{k}": v for k, v in self.head.state_dict().items()}}

    def load_state_dict(self, state):
        self.encoder.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
        self.context.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("context.")})
        self.head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})

    def predict(self, features: Any):
        self.encoder.eval(); self.context.eval(); self.head.eval()
        with self.torch.no_grad():
            mean, logvar = self._forward(features)
        return mean.cpu().numpy(), logvar.exp().sqrt().cpu().numpy()

__all__ = ["RIDInteractionNet"]
