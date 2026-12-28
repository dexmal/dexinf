"""OpenPI-free TorchScript vision boundary for PI0.5 diagnostics.

This is still a PyTorch backend. A native or TensorRT vision implementation
requires a separate parity and latency gate.
"""

from __future__ import annotations

from pathlib import Path


class Pi05TorchscriptVision:
    def __init__(self, artifact: Path, *, device: str, graph: bool = False):
        import torch

        self.device = device
        self.model = torch.jit.load(str(artifact), map_location=device).eval()
        self.use_graph = graph
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        self._masked_embedding = None

    def __call__(self, image):
        import torch

        if (
            tuple(image.shape) != (1, 3, 224, 224)
            or image.dtype != torch.float32
            or str(image.device) != self.device
        ):
            raise ValueError("PI0.5 vision requires CUDA FP32 1x3x224x224")
        channels_last = image.contiguous(memory_format=torch.channels_last)
        if channels_last.stride() != (150528, 1, 672, 3):
            raise ValueError("PI0.5 vision input stride differs")
        with torch.inference_mode():
            if not self.use_graph:
                result = self.model(channels_last)
            else:
                if self.graph is None:
                    self.graph_input = channels_last.clone()
                    stream = torch.cuda.Stream(device=self.device)
                    stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self.model(self.graph_input)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.graph_output = self.model(self.graph_input)
                    self.graph = graph
                self.graph_input.copy_(channels_last)
                self.graph.replay()
                # Each camera's result must survive the next replay.
                result = self.graph_output.clone()
        if tuple(result.shape) != (1, 256, 2048) or result.dtype != torch.bfloat16:
            raise ValueError("PI0.5 vision output geometry differs")
        return result

    def encode_images(self, images, *, cache_masked: bool = False):
        """Return camera embeddings in input order, using the original arithmetic.

        The caller may cache the third image only after verifying that it is
        the constant masked LIBERO camera. Default execution evaluates all
        images on every call.
        """
        if len(images) not in (2, 3):
            raise ValueError("PI0.5 vision requires two or three camera slots")
        embeddings = [self(image) for image in (images[:2] if cache_masked else images)]
        if cache_masked and len(images) == 3:
            if self._masked_embedding is None:
                self._masked_embedding = self(images[2]).detach()
            embeddings.append(self._masked_embedding)
        return embeddings
