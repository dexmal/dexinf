"""Two-camera Thor TensorRT vision, bound to the verified Pi05 vision weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def verify_engine(engine: Path, source_vision: Path) -> dict:
    def digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
        return h.hexdigest()

    report = json.loads((engine.parent / "build.json").read_text())
    if (
        report.get("scope") != "pi05-thor-tensorrt-vision-build"
        or report.get("source_vision_sha256") != digest(source_vision)
        or report.get("engine_sha256") != digest(engine)
        or report.get("target") != "sm_110"
        or report.get("input_shape") != [2, 3, 224, 224]
        or report.get("output_shape") != [2, 256, 2048]
        or report.get("precision") not in ("fp8", "fp16")
        or (
            report["precision"] == "fp8"
            and (
                report.get("fp8_scope") != "mlp-only"
                or len(report.get("quantized_linears", [])) != 54
            )
        )
    ):
        raise ValueError("Pi05 TensorRT vision identity or geometry differs")
    return report


class Pi05TensorRTVision:
    def __init__(self, engine: Path, source_vision: Path, *, device: str):
        import torch
        import tensorrt as trt

        self.report = verify_engine(engine, source_vision)
        if torch.cuda.get_device_capability(device) != (11, 0):
            raise ValueError("Pi05 TensorRT vision requires Thor SM110")
        self.device = device
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine.read_bytes())
        if self.engine is None:
            raise RuntimeError("Pi05 TensorRT engine deserialization failed")
        self.context = self.engine.create_execution_context()
        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if names != {"image", "features"}:
            raise ValueError("Pi05 TensorRT vision tensor names differ")
        self.input = torch.empty((2, 3, 224, 224), dtype=torch.float16, device=device)
        self.output = torch.empty((2, 256, 2048), dtype=torch.float16, device=device)
        for name, tensor in (("image", self.input), ("features", self.output)):
            if (
                tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape)
                or self.engine.get_tensor_dtype(name) != trt.float16
            ):
                raise ValueError("Pi05 TensorRT vision tensor contract differs")
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError("Pi05 TensorRT vision buffer binding failed")
        self.graph = None
        self._masked_embedding = None

    def __call__(self, images):
        import torch

        if len(images) != 2 or any(
            tuple(value.shape) != (1, 3, 224, 224)
            or value.dtype != torch.float32
            or str(value.device) != self.device
            for value in images
        ):
            raise ValueError("Pi05 TensorRT vision needs two CUDA FP32 cameras")
        self.input.copy_(torch.cat(images, dim=0))
        if self.graph is None:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    if not self.context.execute_async_v3(stream.cuda_stream):
                        raise RuntimeError("Pi05 TensorRT vision enqueue failed")
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                if not self.context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("Pi05 TensorRT vision capture failed")
            self.graph = graph
        self.graph.replay()
        return self.output.to(torch.bfloat16)

    def encode_images(self, images, *, cache_masked: bool = False):
        """Return ordered camera embeddings using the unchanged two-image engine.

        The optional third image must be the caller-verified constant masked
        camera. Evaluate it before the real pair, preserving capture order.
        """
        if len(images) not in (2, 3):
            raise ValueError("PI0.5 vision requires two or three camera slots")
        masked_embedding = self._masked_embedding if cache_masked else None
        if len(images) == 3 and masked_embedding is None:
            # Own the cached tensor before the next engine call reuses buffers.
            masked_embedding = self([images[2], images[2]])[0:1].detach().clone()
            if cache_masked:
                self._masked_embedding = masked_embedding
        features = self(images[:2])
        embeddings = [features[0:1], features[1:2]]
        if len(images) == 3:
            embeddings.append(masked_embedding)
        return embeddings
