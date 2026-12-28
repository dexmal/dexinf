"""Optional FP32 exponential moving average of trainable model parameters."""

from __future__ import annotations

import torch


class WeightEMA:
    def __init__(self, model, *, decay: float, start_step: int):
        if isinstance(decay, bool) or not 0 < decay < 1:
            raise ValueError("Weight EMA decay must lie strictly between 0 and 1")
        if type(start_step) is not int or start_step < 0:
            raise ValueError("Weight EMA start_step must be a nonnegative integer")
        self.decay = decay
        self.start_step = start_step
        self.parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not self.parameters:
            raise ValueError("Weight EMA has no trainable parameters")
        self.shadows: dict[str, torch.Tensor] = {}
        self.last_step: int | None = None

    @torch.no_grad()
    def update(self, completed_step: int) -> bool:
        if type(completed_step) is not int or completed_step < 0:
            raise ValueError("completed_step must be a nonnegative integer")
        if self.last_step is not None and completed_step != self.last_step + 1:
            raise ValueError("Weight EMA updates must use consecutive completed steps")
        if completed_step < self.start_step:
            return False
        if not self.shadows:
            self.shadows = {
                name: parameter.detach().float().clone()
                for name, parameter in self.parameters.items()
            }
        else:
            for name, parameter in self.parameters.items():
                shadow = self.shadows[name]
                if parameter.shape != shadow.shape:
                    raise ValueError(f"Invalid weight EMA parameter: {name}")
                shadow.mul_(self.decay).add_(parameter.detach(), alpha=1 - self.decay)
        self.last_step = completed_step
        return True

    def overlay(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.shadows or self.last_step is None:
            raise ValueError("Weight EMA is not initialized")
        if not set(self.shadows).issubset(state):
            raise ValueError("Export state is missing weight EMA parameters")
        result = dict(state)
        for name, shadow in self.shadows.items():
            if not torch.isfinite(shadow).all():
                raise ValueError(f"Nonfinite weight EMA accumulator: {name}")
            target = state[name]
            result[name] = shadow.to(device=target.device, dtype=target.dtype)
        return result

    def record(self) -> dict:
        if self.last_step is None:
            raise ValueError("Weight EMA is not initialized")
        return {
            "kind": "training_weight_ema",
            "decay": self.decay,
            "start_step": self.start_step,
            "last_step": self.last_step,
            "updates": self.last_step - self.start_step,
            "accumulator_dtype": "torch.float32",
            "scope": "trainable_parameters",
            "parameter_tensors": len(self.parameters),
            "parameter_numel": sum(parameter.numel() for parameter in self.parameters.values()),
        }
