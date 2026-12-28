"""Thin optimizer/scheduler integration; OpenDM owns the Muon algorithm."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import torch
from torch import nn

from dexinf.artifacts import file_record
from dexinf.integrations.opendm.source import OPENDM_REVISION, resolve_source


def _muon_module():
    configured = os.environ.get("DEXINF_OPENDM_SOURCE")
    if not configured:
        spec = importlib.util.find_spec("opendm")
        if spec is None or spec.origin is None:
            raise ValueError("MuonAdamW requires the pinned OpenDM checkout on PYTHONPATH")
        configured = Path(spec.origin).resolve().parents[1]
    source = resolve_source(configured)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = importlib.import_module("opendm.optimizer.muon_adamw")
    if Path(module.__file__).resolve() != source / "opendm/optimizer/muon_adamw.py":
        raise ValueError("Loaded MuonAdamW is not from the pinned OpenDM checkout")
    return module


def prepare_optimizer(model, recipe):
    """Mark original matrices before wrapping can flatten/shard parameters."""
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise ValueError("Optimizer has no trainable parameters")
    result = {
        "name": recipe.optim,
        "parameter_policy": recipe.optimizer_parameter_policy,
        "working_parameter_dtypes": sorted({str(p.dtype) for p in trainable.values()}),
        "master_parameter_dtype": (
            "torch.float32" if recipe.optimizer_parameter_policy == "fp32_master" else None
        ),
        "trainable_parameter_tensors": len(trainable),
        "trainable_numel": sum(p.numel() for p in trainable.values()),
    }
    if recipe.optim == "muon_adamw":
        upstream = _muon_module()
        selected = upstream.mark_muon_parameters(model)
        result.update(
            opendm_revision=OPENDM_REVISION,
            implementation=file_record(Path(upstream.__file__)),
            muon_parameter_names=selected,
            muon_parameter_shapes={name: list(trainable[name].shape) for name in selected},
            muon_numel=sum(trainable[name].numel() for name in selected),
            adamw_parameter_names=[name for name in trainable if name not in set(selected)],
            muon_moonlight_scale=True,
        )
    return result


def _direct_optimizer(model, recipe):
    common = dict(
        lr=recipe.learning_rate,
        betas=(recipe.adam_beta1, recipe.adam_beta2),
        eps=recipe.adam_epsilon,
        weight_decay=recipe.weight_decay,
    )
    if recipe.optim == "muon_adamw":
        optimizer = _muon_module().MuonAdamW(
            model,
            **common,
            muon_momentum=recipe.muon_momentum,
            muon_nesterov=recipe.muon_nesterov,
            muon_ns_steps=recipe.muon_ns_steps,
            muon_lr_scale=recipe.muon_lr_scale,
            muon_moonlight_coefficient=recipe.muon_moonlight_coefficient,
        )
    else:
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            **common,
        )
    return optimizer


class FP32MasterOptimizer(torch.optim.Optimizer):
    """Update persistent FP32 masters for a BF16 working model.

    Forward, backward, DDP reduction and gradient clipping continue to use the
    working BF16 parameters. ``step`` promotes the already-clipped gradients,
    updates FP32 masters with the selected optimizer, and copies the result
    back to the working parameters. Gradient buffers are retained to avoid a
    multi-gigabyte allocation on every update while preserving ``None`` grad
    behavior for AdamW parameters.
    """

    def __init__(self, working: nn.Module, recipe):
        self.working = working
        self._domain = tuple(
            (name, id(parameter), parameter.requires_grad)
            for name, parameter in working.named_parameters()
        )
        self.master_module = nn.Module()
        self.pairs = []
        self._gradient_buffers = []
        for index, (name, parameter) in enumerate(working.named_parameters()):
            if not parameter.requires_grad:
                continue
            if parameter.dtype != torch.bfloat16:
                raise ValueError(f"fp32_master requires BF16 working trainable parameters: {name}")
            master = nn.Parameter(parameter.detach().float().clone())
            if hasattr(parameter, "_opendm_muon_shape"):
                master._opendm_muon_shape = parameter._opendm_muon_shape
            self.master_module.register_parameter(f"parameter_{index}", master)
            self.pairs.append((name, parameter, master))
            # Allocate only when this parameter first participates. AdaRMS can
            # leave valid trainable tensors unused in an actual forward.
            self._gradient_buffers.append(None)
        if not self.pairs:
            raise ValueError("Optimizer has no trainable parameters")
        self.inner = _direct_optimizer(self.master_module, recipe)
        # LRScheduler requires an Optimizer instance and mutates param_groups.
        # Keep the wrapper and inner optimizer on the exact same group/state
        # objects so schedule changes are consumed by the actual update.
        super().__init__(self.inner.param_groups, self.inner.defaults)
        self.param_groups = self.inner.param_groups
        self.state = self.inner.state
        self.defaults = self.inner.defaults

    @property
    def working_parameters(self):
        return tuple(working for _, working, _ in self.pairs)

    @property
    def master_parameters(self):
        return tuple(master for _, _, master in self.pairs)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("fp32_master does not support optimizer closures")
        current = tuple(
            (name, id(parameter), parameter.requires_grad)
            for name, parameter in self.working.named_parameters()
        )
        if current != self._domain:
            raise ValueError("Working parameter or freeze domain changed")
        for index, ((name, working, master), buffer) in enumerate(
            zip(self.pairs, self._gradient_buffers, strict=True)
        ):
            if working.dtype != torch.bfloat16 or master.dtype != torch.float32:
                raise ValueError(f"fp32_master precision contract changed: {name}")
            gradient = working.grad
            if gradient is None:
                master.grad = None
                continue
            if gradient.is_sparse or gradient.shape != working.shape:
                raise ValueError(f"Invalid working gradient: {name}")
            if buffer is None:
                buffer = torch.empty_like(master)
                self._gradient_buffers[index] = buffer
            buffer.copy_(gradient)
            master.grad = buffer
        loss = self.inner.step()
        for _, working, master in self.pairs:
            working.copy_(master)
        return loss

    def zero_grad(self, set_to_none: bool = True):
        self.working.zero_grad(set_to_none=set_to_none)
        self.inner.zero_grad(set_to_none=set_to_none)


def build_optimizer(model, recipe):
    parameters = {id(p): p for p in model.parameters() if p.requires_grad}
    optimizer = (
        FP32MasterOptimizer(model, recipe)
        if recipe.optimizer_parameter_policy == "fp32_master"
        else _direct_optimizer(model, recipe)
    )
    covered = (
        [id(parameter) for parameter in optimizer.working_parameters]
        if isinstance(optimizer, FP32MasterOptimizer)
        else [id(p) for group in optimizer.param_groups for p in group["params"]]
    )
    if len(covered) != len(set(covered)) or set(covered) != set(parameters):
        raise ValueError("Optimizer parameter groups do not exactly cover the trainable model")
    if isinstance(optimizer, FP32MasterOptimizer):
        masters = [id(parameter) for parameter in optimizer.master_parameters]
        if len(masters) != len(set(masters)) or len(masters) != len(covered):
            raise ValueError("FP32 master parameters do not exactly cover the working model")
    return optimizer


def build_scheduler(optimizer, recipe):
    if recipe.scheduler == "constant":
        return None
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    # LambdaLR initializes at completed-update count 0: warmup starts with LR0.
    # Call scheduler.step() after each optimizer.step(), as historical Trainer did.
    return get_cosine_with_min_lr_schedule_with_warmup(
        optimizer,
        num_warmup_steps=recipe.warmup_steps,
        num_training_steps=recipe.scheduler_steps or recipe.steps,
        min_lr_rate=recipe.min_lr_rate,
    )


def learning_rate_for_update(optimizer, recipe, completed_steps):
    if recipe.scheduler == "constant":
        # Preserve the original dexinf AdamW probe's optional warmup behavior.
        lr = recipe.learning_rate * (
            min(1.0, (completed_steps + 1) / recipe.warmup_steps) if recipe.warmup_steps else 1.0
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
    return float(optimizer.param_groups[0]["lr"])
