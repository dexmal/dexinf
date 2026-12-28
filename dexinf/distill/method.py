"""Framework-owned SnapFlow mathematics, independent of DM05 architecture.

The recovered implementation uses an online two-half-step teacher with diagonal
current/target time conditioning. Velocity clipping is part of this recipe.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .config import SnapFlowRecipe, exact_count


def action_mask_for(action, mask):
    if action.ndim != 3 or not action.is_floating_point():
        raise ValueError("action must be a floating [batch, chunk, action_dim] tensor")
    if mask is None:
        raise ValueError("An explicit valid-action mask is required")
    if not torch.isfinite(action).all():
        raise ValueError("action must be finite")
    if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("action_mask must contain only zeros/ones")
    try:
        result = torch.broadcast_to(mask.to(device=action.device, dtype=torch.bool), action.shape)
    except RuntimeError as error:
        raise ValueError("action_mask is not broadcastable to action") from error
    if torch.any(result.sum((1, 2)) == 0):
        raise ValueError("Every sample must contain at least one valid action element")
    return result


def sample_time(uniform_quantile, sampler="beta_1p5_1"):
    if not torch.isfinite(uniform_quantile).all() or torch.any(
        (uniform_quantile < 0) | (uniform_quantile > 1)
    ):
        raise ValueError("time quantiles must be finite and in [0, 1]")
    if sampler == "uniform":
        return uniform_quantile
    if sampler != "beta_1p5_1":
        raise ValueError("Unknown time sampler")
    # Do not promote the random quantile here. The original sequence casts u
    # to action.dtype before pow; autocast determines the pow result dtype.
    return uniform_quantile.pow(1.0 / 1.5) * 0.999 + 0.001


def masked_mse(prediction, target, mask):
    error = (prediction.float() - target.float()).square()
    return (error * mask).sum((1, 2)) / mask.sum((1, 2))


@dataclass
class SnapFlowOutput:
    loss: torch.Tensor
    fm_loss: torch.Tensor | None
    shortcut_loss: torch.Tensor | None
    saturation_rate: torch.Tensor
    fm_samples: int
    shortcut_samples: int
    suffix_invocations: int
    suffix_sample_equivalent: int


class SnapFlowMethod:
    def __init__(self, recipe: SnapFlowRecipe):
        self.recipe = recipe

    def compute_loss(
        self,
        adapter,
        batch,
        *,
        branch="mixed",
        noise=None,
        time_u=None,
        shortcut_weight=None,
    ):
        action = batch["action"]
        mask = action_mask_for(action, batch.get("action_mask"))
        batch_size = action.shape[0]
        if noise is None:
            noise = torch.randn_like(action)
        elif noise.shape != action.shape:
            raise ValueError("noise must exactly match action.shape")
        noise = noise.to(device=action.device, dtype=action.dtype)
        if not torch.isfinite(noise).all():
            raise ValueError("noise must be finite")
        if time_u is None:
            time_u = torch.rand(batch_size, device=action.device, dtype=action.dtype)
        elif time_u.shape != (batch_size,):
            raise ValueError("time_u must have shape [batch]")
        times = sample_time(
            time_u.to(device=action.device, dtype=action.dtype),
            self.recipe.time_sampler,
        )
        if branch == "mixed":
            fm_count = exact_count(self.recipe.fm_fraction, batch_size)
        elif branch in {"flow_matching", "shortcut"}:
            fm_count = batch_size if branch == "flow_matching" else 0
        else:
            raise ValueError(f"Unknown branch: {branch}")
        fm_ids = torch.arange(fm_count, device=action.device)
        sc_ids = torch.arange(fm_count, batch_size, device=action.device)
        # Frozen prefix work is performed once, inside the wrapped forward.
        condition = adapter.prepare_condition(batch)
        x = torch.empty_like(action)
        current = torch.empty_like(times)
        target_time = torch.empty_like(times)
        target = torch.empty_like(action)
        saturated = torch.zeros((), device=action.device, dtype=torch.float32)
        valid = torch.zeros_like(saturated)

        def clip(raw, selected_mask):
            nonlocal saturated, valid
            if raw.shape != selected_mask.shape or not torch.isfinite(raw).all():
                raise ValueError("velocity must be finite and match action.shape")
            saturated = (
                saturated + ((raw.detach().abs() > self.recipe.velocity_clip) & selected_mask).sum()
            )
            valid = valid + selected_mask.sum()
            return raw.clamp(-self.recipe.velocity_clip, self.recipe.velocity_clip) * selected_mask

        if fm_count:
            t = times[:fm_count, None, None]
            fm_x = ((1 - t) * action[:fm_count] + t * noise[:fm_count]) * mask[:fm_count]
            x.index_copy_(0, fm_ids, fm_x.to(x.dtype))
            current.index_copy_(0, fm_ids, times[:fm_count].to(current.dtype))
            target_time.index_copy_(0, fm_ids, times[:fm_count].to(target_time.dtype))
            target.index_copy_(
                0,
                fm_ids,
                ((noise[:fm_count] - action[:fm_count]) * mask[:fm_count]).to(target.dtype),
            )
        sc_count = batch_size - fm_count
        if sc_count:
            sc_mask = mask[fm_count:]
            sc_condition = adapter.select_condition(condition, sc_ids)
            ones = torch.ones(sc_count, device=action.device, dtype=action.dtype)
            halves = torch.full_like(ones, 0.5)
            x1 = noise[fm_count:] * sc_mask
            with torch.no_grad():
                v1 = clip(adapter.velocity(x1, ones, ones, sc_condition, sc_mask), sc_mask)
                x_half = (x1 - 0.5 * v1) * sc_mask
                v_half = clip(
                    adapter.velocity(x_half, halves, halves, sc_condition, sc_mask),
                    sc_mask,
                )
                sc_target = (0.5 * (v1 + v_half)).detach() * sc_mask
            x.index_copy_(0, sc_ids, x1.to(x.dtype))
            current.index_copy_(0, sc_ids, ones.to(current.dtype))
            target_time.index_fill_(0, sc_ids, 0.0)
            target.index_copy_(0, sc_ids, sc_target.to(target.dtype))
        prediction = clip(adapter.velocity(x, current, target_time, condition, mask), mask)
        per_sample = masked_mse(prediction, target, mask)
        effective_shortcut_weight = (
            self.recipe.shortcut_weight if shortcut_weight is None else shortcut_weight
        )
        if (
            isinstance(effective_shortcut_weight, bool)
            or not math.isfinite(effective_shortcut_weight)
            or effective_shortcut_weight <= 0
        ):
            raise ValueError("shortcut_weight must be positive and finite")
        weights = torch.ones_like(per_sample)
        weights[fm_count:] = effective_shortcut_weight
        return SnapFlowOutput(
            loss=(per_sample * weights).mean(),
            fm_loss=per_sample[:fm_count].mean() if fm_count else None,
            shortcut_loss=per_sample[fm_count:].mean() if sc_count else None,
            saturation_rate=saturated / valid,
            fm_samples=fm_count,
            shortcut_samples=sc_count,
            suffix_invocations=1 + (2 if sc_count else 0),
            suffix_sample_equivalent=batch_size + 2 * sc_count,
        )

    @torch.no_grad()
    def sample(self, adapter, condition, noise, action_mask):
        mask = action_mask_for(noise, action_mask)
        x = noise * mask
        ones = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        velocity = adapter.velocity(x, ones, torch.zeros_like(ones), condition, mask)
        if not torch.isfinite(velocity).all():
            raise ValueError("Nonfinite single-step velocity")
        return (
            x - velocity.clamp(-self.recipe.velocity_clip, self.recipe.velocity_clip) * mask
        ) * mask


class DistillationModule(nn.Module):
    """DDP/FSDP wrap this module, so all model work belongs to its forward."""

    def __init__(self, adapter, recipe):
        super().__init__()
        self.adapter = adapter
        self.method = SnapFlowMethod(recipe)

    def forward(
        self,
        batch,
        branch="mixed",
        noise=None,
        time_u=None,
        shortcut_weight=None,
    ):
        return self.method.compute_loss(
            self.adapter,
            batch,
            branch=branch,
            noise=noise,
            time_u=time_u,
            shortcut_weight=shortcut_weight,
        )
