"""Persistent native PI0.5 action/time conditioning diagnostic."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from tools.scripts.pi05_expert_stack_native_parity import F32, Stage
from dexinf.artifacts import hash_file as sha256


class NativeConditioning:
    def __init__(self, converted: Path, library: Path, *, device: str, snapflow: bool = False):
        import torch
        from safetensors import safe_open

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("Native PI0.5 conditioning requires CUDA")
        self.library_sha256 = sha256(library)
        self.snapflow = snapflow
        self.device = device
        names = (
            "action_in_proj.weight",
            "action_in_proj.bias",
            "time_mlp_in.weight",
            "time_mlp_in.bias",
            "time_mlp_out.weight",
            "time_mlp_out.bias",
        )
        shapes = ((1024, 32), (1024,), (1024, 1024), (1024,), (1024, 1024), (1024,))
        if snapflow:
            names += tuple(
                f"target_time_mlp.{layer}.{suffix}"
                for layer in ("in_proj", "out_proj")
                for suffix in ("weight", "bias")
            )
            shapes += ((1024, 1024), (1024,), (1024, 1024), (1024,))
        with safe_open(converted / "model.safetensors", framework="pt", device="cpu") as reader:
            weights = [reader.get_tensor(name) for name in names]
        expected_dtype = torch.float32 if snapflow else torch.bfloat16
        if any(
            t.dtype != expected_dtype or tuple(t.shape) != shape
            for t, shape in zip(weights, shapes, strict=True)
        ):
            raise ValueError("Native PI0.5 conditioning weight dtype/shape differs")
        host = [np.ascontiguousarray(t.float().numpy()) for t in weights]
        self.stage = Stage(
            library,
            "conditioning",
            [F32] * len(weights),
            [F32, ctypes.c_float, *([F32] * 6)],
            int(device.split(":", 1)[1]),
            *host,
            create_symbol="pi05_conditioning_create_with_target" if snapflow else None,
        )
        try:
            if snapflow:
                from tools.scripts.pi05_full_step_graph import _enqueue

                embedding = np.empty(1024, np.float32)
                function = self.stage.native.pi05_conditioning_time_embedding
                function.argtypes = [ctypes.c_float, F32, ctypes.c_void_p, ctypes.c_size_t]
                function.restype = ctypes.c_int
                if function(0.0, embedding, self.stage.error, len(self.stage.error)):
                    raise RuntimeError(self.stage.error.value.decode())
                target_embedding = torch.from_numpy(embedding).to(device)
                self.target_condition_device = torch.empty(1024, device=device, dtype=torch.float32)
                _enqueue(
                    self.stage,
                    "pi05_conditioning_prepare_target_device",
                    target_embedding.data_ptr(),
                    self.target_condition_device.data_ptr(),
                    torch.cuda.current_stream(device).cuda_stream,
                )
                self.target_condition = self.target_condition_device.cpu().numpy().copy()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stage.close()

    def run(self, x: np.ndarray, time: np.float32) -> tuple[np.ndarray, np.ndarray]:
        if (
            x.shape != (1, 10, 32)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or not np.isfinite(time)
        ):
            raise ValueError("Native PI0.5 conditioning action/time differs")
        output = [
            np.empty(shape, np.float32)
            for shape in ((1024,), (10, 1024), (1024,), (1024,), (1024,), (1024,))
        ]
        self.stage.run(np.ascontiguousarray(x.reshape(10, 32)), np.float32(time), *output)
        action = np.ascontiguousarray(output[1].reshape(1, 10, 1024))
        condition = np.ascontiguousarray(output[5].reshape(1, 1024))
        if self.snapflow:
            condition = condition + self.target_condition[None, :]
        if not np.isfinite(action).all() or not np.isfinite(condition).all():
            raise ValueError("Native PI0.5 conditioning output is nonfinite")
        return action, condition
