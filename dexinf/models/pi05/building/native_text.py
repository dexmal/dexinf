"""Persistent native PI0.5 PaliGemma text embedding for diagnostic inference."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from dexinf.artifacts import hash_file as sha256


class NativeTextEmbedding:
    def __init__(self, converted: Path, library: Path, *, device: str):
        import torch
        from safetensors import safe_open

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("Native PI0.5 text embedding requires a named CUDA GPU")
        with safe_open(converted / "model.safetensors", framework="pt", device="cpu") as reader:
            weight = reader.get_tensor("paligemma_with_expert.paligemma.lm_head.weight")
        if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (257152, 2048):
            raise ValueError("PI0.5 tied text embedding weight differs")
        weights = np.ascontiguousarray(weight.view(torch.int16).numpy().view(np.uint16))
        self.library_sha256 = sha256(library)
        self.device = device
        self.native = ctypes.CDLL(str(library.resolve(strict=True)))
        self.create = self.native.pi05_text_embedding_create
        self.create.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.create.restype = ctypes.c_int
        self.evaluate = self.native.pi05_text_embedding_run
        self.evaluate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.evaluate.restype = ctypes.c_int
        self.destroy = self.native.pi05_text_embedding_destroy
        self.destroy.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        error = ctypes.create_string_buffer(2048)
        status = self.create(
            int(device.split(":", 1)[1]),
            weights.ctypes.data,
            ctypes.byref(self.handle),
            error,
            len(error),
        )
        if status:
            raise RuntimeError(
                f"Native PI0.5 text embedding create: {status} {error.value.decode()}"
            )

    def close(self) -> None:
        if self.handle:
            self.destroy(self.handle)
            self.handle = ctypes.c_void_p()

    def run(self, token_ids: np.ndarray) -> np.ndarray:
        source = np.asarray(token_ids)
        if (
            source.shape != (200,)
            or source.dtype.kind not in "iu"
            or np.any(source < 0)
            or np.any(source >= 257152)
        ):
            raise ValueError("PI0.5 token IDs must be 200 in-vocabulary values")
        ids = np.ascontiguousarray(source, dtype=np.int32)
        output = np.empty((1, 200, 2048), dtype=np.uint16)
        error = ctypes.create_string_buffer(2048)
        status = self.evaluate(self.handle, ids.ctypes.data, output.ctypes.data, error, len(error))
        if status:
            raise RuntimeError(f"Native PI0.5 text embedding run: {status} {error.value.decode()}")
        return output

    def run_device(self, token_ids):
        import torch

        if (
            not isinstance(token_ids, torch.Tensor)
            or token_ids.shape != (200,)
            or token_ids.dtype != torch.int32
            or str(token_ids.device) != self.device
            or not token_ids.is_contiguous()
        ):
            raise ValueError("Pi05 device token IDs require contiguous CUDA INT32 [200]")
        # IDs originate from the verified tokenizer, which bounds the vocabulary.
        output = torch.empty((1, 200, 2048), device=self.device, dtype=torch.uint16)
        function = self.native.pi05_text_embedding_run_device
        function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t]
        function.restype = ctypes.c_int
        error = ctypes.create_string_buffer(2048)
        status = function(
            self.handle,
            token_ids.data_ptr(),
            output.data_ptr(),
            torch.cuda.current_stream(self.device).cuda_stream,
            error,
            len(error),
        )
        if status:
            raise RuntimeError(f"Pi05 device text embedding: {error.value.decode()}")
        return output
