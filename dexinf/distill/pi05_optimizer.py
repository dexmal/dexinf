"""FP32 AdamW updates while retaining OpenPI's mixed working-parameter dtypes."""

from __future__ import annotations

import torch


class PI05MasterAdamW:
    """Keep original FP32 parameters direct and BF16 parameters backed by masters.

    Model parameter dtype controls upstream residual arithmetic, so converting
    the whole expert to FP32 and relying on autocast is not equivalent.
    """

    def __init__(self, model, recipe):
        self.entries = []
        for name, working in model.named_parameters():
            if not working.requires_grad:
                continue
            if working.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"Unsupported PI05 trainable dtype: {name}: {working.dtype}")
            master = (
                working
                if working.dtype == torch.float32
                else torch.nn.Parameter(working.detach().float().clone())
            )
            self.entries.append((name, working, master))
        if not self.entries:
            raise ValueError("No trainable action parameters")
        self.inner = torch.optim.AdamW(
            [master for _, _, master in self.entries],
            lr=recipe.learning_rate,
            betas=(recipe.adam_beta1, recipe.adam_beta2),
            eps=recipe.adam_epsilon,
            weight_decay=recipe.weight_decay,
        )

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self):
        for _, working, _ in self.entries:
            working.grad = None
        self.inner.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, max_grad_norm):
        for name, working, master in self.entries:
            if working is master:
                continue
            if working.grad is None:
                master.grad = None
            elif working.grad.is_sparse:
                raise ValueError(f"Sparse PI05 gradient: {name}")
            else:
                master.grad = working.grad.detach().float()
        norm = torch.nn.utils.clip_grad_norm_(
            [master for _, _, master in self.entries],
            max_grad_norm,
            error_if_nonfinite=True,
        )
        self.inner.step()
        for _, working, master in self.entries:
            if working is not master:
                working.copy_(master)
        return norm

    def summary(self):
        return {
            "policy": "original_mixed_working_dtypes_fp32_adamw",
            "fp32_direct_numel": sum(p.numel() for _, p, m in self.entries if p is m),
            "bf16_master_numel": sum(p.numel() for _, p, m in self.entries if p is not m),
            "parameters": [
                {
                    "name": n,
                    "shape": list(p.shape),
                    "working_dtype": str(p.dtype),
                    "optimizer_dtype": str(m.dtype),
                    "separate_master": p is not m,
                }
                for n, p, m in self.entries
            ],
        }
