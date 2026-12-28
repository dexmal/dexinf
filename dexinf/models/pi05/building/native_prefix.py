"""Persistent host-orchestrated native PI0.5 PaliGemma prefix cascade.

The caller supplies prefix embeddings and may select a generated native RoPE
table. Every transformer layer and returned expert K/V is native.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from dexinf.models.pi05.building.native_stage import F32, U16, Stage, bits
from dexinf.artifacts import hash_file as sha256


def validate_fa2_mask(valid: np.ndarray, prefix_tokens: int) -> None:
    """Accept contiguous tokens or the original masked third-camera slot."""
    if prefix_tokens == 968 and not np.any(valid[512:768]):
        valid = np.concatenate((valid[:512], valid[768:]))
    if not valid[0] or np.any(np.diff(valid.astype(np.int8)) > 0):
        raise ValueError(
            "PI0.5 FA2 requires leading valid tokens with only the optional "
            "968-token third-camera gap"
        )


class NativePrefixStack:
    def __init__(
        self,
        converted: Path,
        library_dir: Path,
        *,
        device: str,
        mixed_weights: bool = False,
        graph: bool = False,
        generated_rope: bool = False,
    ):
        import torch
        from safetensors import safe_open

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("Native PI0.5 prefix requires a named CUDA device")
        gpu = int(device.split(":", 1)[1])
        from dexinf.models.pi05.building.native_geometry import prefix_tokens

        self.prefix_tokens = prefix_tokens(library_dir)
        self.device = device
        self.use_graph = graph
        self.graph = None
        self.fused_mlp_norm = False
        self._graph_inputs = None
        self._graph_caches = None
        self._graph_live = None
        self.cache_layout = os.environ.get("PI05_PORT_LAYOUT_CACHE") == "1"
        self.fused_qkv_rope = os.environ.get("PI05_PORT_FUSED_QKV_ROPE") == "1"
        self._layout_cache_key = None
        self._layout_cache_device = None
        self.layout_cache_hits = 0
        self.layout_cache_misses = 0
        attention_library = ctypes.CDLL(
            str((library_dir / "libpi05-prefix-attention.so").resolve(strict=True))
        )
        self.fa2 = hasattr(attention_library, "pi05_prefix_attention_is_fa2")
        self.layout_library = ctypes.CDLL(
            str((library_dir / "libpi05-prefix-layout.so").resolve(strict=True))
        )
        self.library_sha256 = {
            name: sha256(library_dir / f"libpi05-prefix-{name}.so")
            for name in ("norm", "qkv", "rope", "attention", "attention-output", "mlp", "layout")
        }
        self.skip_unused_output_copies = hasattr(
            ctypes.CDLL(
                str((library_dir / "libpi05-prefix-attention-output.so").resolve(strict=True))
            ),
            "pi05_prefix_attention_output_supports_optional_projection",
        ) and hasattr(
            ctypes.CDLL(str((library_dir / "libpi05-prefix-mlp.so").resolve(strict=True))),
            "pi05_prefix_mlp_supports_optional_output",
        )
        self.generated_rope = generated_rope
        if generated_rope:
            rope_library = library_dir / "libpi05-expert-rope-generated.so"
            self.library_sha256["rope_table"] = sha256(rope_library)
            self.rope_table_library = ctypes.CDLL(str(rope_library.resolve(strict=True)))
            generate_rope = self.rope_table_library.pi05_expert_rope_generate_table
            generate_rope.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            generate_rope.restype = ctypes.c_int
            self.rope_cosine = np.empty((1024, 256), dtype=np.uint16)
            self.rope_sine = np.empty_like(self.rope_cosine)
            error = ctypes.create_string_buffer(2048)
            status = generate_rope(
                1024, self.rope_cosine.ctypes.data, self.rope_sine.ctypes.data, error, len(error)
            )
            if status:
                raise RuntimeError(
                    f"Native PI0.5 prefix RoPE table: {status} {error.value.decode()}"
                )
        self.handles = []

        def stage(name, stem, create_types, run_types, *args):
            handle = Stage(
                library_dir / f"libpi05-{name}.so", stem, create_types, run_types, gpu, *args
            )
            self.handles.append(handle)
            return handle

        def weight(reader, name, shape):
            tensor = reader.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(f"PI0.5 native prefix weight differs: {name}")
            return bits(tensor)

        self.layers = []
        try:
            self.rope = stage("prefix-rope", "prefix_rope", [], [U16] * 8)
            with safe_open(converted / "model.safetensors", framework="pt", device="cpu") as reader:
                for index in range(18):
                    base = f"paligemma_with_expert.paligemma.model.language_model.layers.{index}."
                    raw_norm = reader.get_tensor(base + "input_layernorm.weight")
                    raw_post = reader.get_tensor(base + "post_attention_layernorm.weight")
                    norm_dtype = torch.float32 if mixed_weights else torch.bfloat16
                    if any(
                        weight.dtype != norm_dtype or tuple(weight.shape) != (2048,)
                        for weight in (raw_norm, raw_post)
                    ):
                        raise ValueError("PI0.5 prefix norm geometry differs")
                    norm_weight = np.ascontiguousarray(raw_norm.float().numpy())
                    post_weight = np.ascontiguousarray(raw_post.float().numpy())
                    first_norm = stage(
                        "prefix-norm",
                        "prefix_norm",
                        [F32, ctypes.c_float],
                        [U16, U16],
                        norm_weight,
                        np.float32(1e-6),
                    )
                    qkv = stage(
                        "prefix-qkv",
                        "prefix_qkv",
                        [U16] * 3,
                        [U16] * 4,
                        weight(reader, base + "self_attn.q_proj.weight", (2048, 2048)),
                        weight(reader, base + "self_attn.k_proj.weight", (256, 2048)),
                        weight(reader, base + "self_attn.v_proj.weight", (256, 2048)),
                    )
                    attention = stage(
                        "prefix-attention",
                        "prefix_attention",
                        [F32],
                        [U16] * 4,
                        np.zeros((self.prefix_tokens, self.prefix_tokens), np.float32),
                    )
                    output = stage(
                        "prefix-attention-output",
                        "prefix_attention_output",
                        [U16],
                        [U16, U16, ctypes.c_void_p, U16]
                        if self.skip_unused_output_copies
                        else [U16] * 4,
                        weight(reader, base + "self_attn.o_proj.weight", (2048, 2048)),
                    )
                    post_norm = stage(
                        "prefix-norm",
                        "prefix_norm",
                        [F32, ctypes.c_float],
                        [U16, U16],
                        post_weight,
                        np.float32(1e-6),
                    )
                    mlp = stage(
                        "prefix-mlp",
                        "prefix_mlp",
                        [U16] * 3,
                        [U16, U16, ctypes.c_void_p, U16]
                        if self.skip_unused_output_copies
                        else [U16] * 4,
                        weight(reader, base + "mlp.gate_proj.weight", (16384, 2048)),
                        weight(reader, base + "mlp.up_proj.weight", (16384, 2048)),
                        weight(reader, base + "mlp.down_proj.weight", (2048, 16384)),
                    )
                    if hasattr(mlp.native, "pi05_prefix_mlp_set_norm"):
                        function = mlp.native.pi05_prefix_mlp_set_norm
                        function.argtypes = [ctypes.c_void_p, F32, ctypes.c_void_p, ctypes.c_size_t]
                        function.restype = ctypes.c_int
                        if function(mlp.handle, post_weight, mlp.error, len(mlp.error)):
                            raise RuntimeError(mlp.error.value.decode())
                    if self.fused_qkv_rope and not hasattr(
                        qkv.native, "pi05_prefix_qkv_run_rope_device"
                    ):
                        raise RuntimeError("Requested Pi05 fused QKV/RoPE ABI is unavailable")
                    self.layers.append((first_norm, qkv, attention, output, post_norm, mlp))
        except BaseException:
            self.close()
            raise

    def close(self):
        self.graph = None
        self._graph_caches = self._graph_live = self._graph_inputs = None
        self._layout_cache_key = self._layout_cache_device = None
        for handle in reversed(self.handles):
            handle.close()
        self.handles.clear()

    def quantization_scales(self, values=None):
        """Read dynamic ranges or freeze calibrated NVFP4 ranges before capture."""
        set_values = values is not None
        if set_values and self.graph is not None:
            raise ValueError("Set Pi05 quantization scales before graph capture")
        values = (
            np.zeros((17, 2), np.float32)
            if values is None
            else np.ascontiguousarray(values, dtype=np.float32)
        )
        if values.shape != (17, 2) or (
            set_values and (not np.isfinite(values).all() or np.any(values <= 0))
        ):
            raise ValueError("Pi05 NVFP4 scales require positive finite 17x2 values")
        for index, layer in enumerate(self.layers[:-1]):
            stage = layer[-1]
            function = stage.native.pi05_prefix_mlp_quantization_scales
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            function.restype = ctypes.c_int
            status = function(
                stage.handle,
                values[index].ctypes.data,
                int(set_values),
                stage.error,
                len(stage.error),
            )
            if status:
                raise RuntimeError(f"Pi05 NVFP4 scales: {stage.error.value.decode()}")
        if set_values:
            self.fused_mlp_norm = all(
                hasattr(layer[-1].native, "pi05_prefix_mlp_run_norm_device")
                for layer in self.layers[:-1]
            )
        return values

    def has_device_path(self) -> bool:
        symbols = (
            (self.layers[0][0], "pi05_prefix_norm_run_device"),
            (self.layers[0][1], "pi05_prefix_qkv_run_device"),
            (self.rope, "pi05_prefix_rope_run_device"),
            (self.layers[0][2], "pi05_prefix_attention_run_device"),
            (self.layers[0][3], "pi05_prefix_attention_output_run_device"),
            (self.layers[0][5], "pi05_prefix_mlp_run_device"),
        )
        return all(hasattr(stage.native, symbol) for stage, symbol in symbols)

    def run(
        self,
        embeddings: np.ndarray,
        valid_mask: np.ndarray,
        cosine: np.ndarray | None,
        sine: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if (
            embeddings.shape != (1, self.prefix_tokens, 2048)
            or embeddings.dtype != np.uint16
            or valid_mask.shape != (self.prefix_tokens,)
            or valid_mask.dtype != np.uint8
            or np.any(valid_mask > 1)
        ):
            raise ValueError("Dynamic PI0.5 native prefix input geometry differs")
        if self.generated_rope:
            if cosine is not None or sine is not None:
                raise ValueError("Generated PI0.5 prefix RoPE takes no external table")
        elif (
            cosine is None
            or sine is None
            or cosine.shape != (1, self.prefix_tokens, 256)
            or cosine.dtype != np.uint16
            or sine.shape != cosine.shape
            or sine.dtype != np.uint16
        ):
            raise ValueError("Dynamic PI0.5 native prefix RoPE geometry differs")
        valid = np.ascontiguousarray(valid_mask)
        if self.fa2:
            validate_fa2_mask(valid, self.prefix_tokens)
        positions = np.empty(self.prefix_tokens, np.int32)
        suffix_positions = np.empty(10, np.int32)
        attention_mask = np.empty((self.prefix_tokens, self.prefix_tokens), np.float32)
        suffix_mask = np.empty((10, (self.prefix_tokens + 10)), np.float32)
        generate = self.layout_library.pi05_libero_prefix_layout_generate
        generate.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
        generate.restype = ctypes.c_int
        error = ctypes.create_string_buffer(2048)
        status = generate(
            valid.ctypes.data,
            positions.ctypes.data,
            suffix_positions.ctypes.data,
            attention_mask.ctypes.data,
            suffix_mask.ctypes.data,
            error,
            len(error),
        )
        if status:
            raise RuntimeError(f"Native PI0.5 prefix layout: {error.value.decode()}")
        if self.generated_rope:
            if np.any(positions < -1) or np.any(positions >= 1024):
                raise ValueError("PI0.5 prefix position exceeds native RoPE table")
            indices = np.abs(positions)
            cosine = np.ascontiguousarray(self.rope_cosine[indices][None, ...])
            sine = np.ascontiguousarray(self.rope_sine[indices][None, ...])
            sine[0, positions < 0] ^= np.uint16(0x8000)
        hidden = np.ascontiguousarray(embeddings)
        caches = []
        for layer_index, (first_norm, qkv, attention, output, post_norm, mlp) in enumerate(
            self.layers
        ):
            update = attention.native.pi05_prefix_attention_update_mask
            update.argtypes = [ctypes.c_void_p, F32, ctypes.c_void_p, ctypes.c_size_t]
            update.restype = ctypes.c_int
            error.value = b""
            status = update(attention.handle, attention_mask, error, len(error))
            if status:
                raise RuntimeError(
                    f"Native PI0.5 prefix mask upload: {status} {error.value.decode()}"
                )
            norm = np.empty_like(hidden)
            first_norm.run(hidden, norm)
            query = np.empty((1, self.prefix_tokens, 2048), np.uint16)
            key = np.empty((1, self.prefix_tokens, 256), np.uint16)
            value = np.empty_like(key)
            qkv.run(norm, query, key, value)
            rotated = np.empty_like(query)
            cache_key = np.empty((1, 1, self.prefix_tokens, 256), np.uint16)
            cache_value = np.empty_like(cache_key)
            self.rope.run(query, key, value, cosine, sine, rotated, cache_key, cache_value)
            caches.append((cache_key, cache_value))
            if layer_index == len(self.layers) - 1:
                break  # The final layer's hidden state is not consumed.
            context = np.empty_like(query)
            attention.run(rotated, cache_key, cache_value, context)
            residual = np.empty_like(hidden)
            projection = None if self.skip_unused_output_copies else np.empty_like(hidden)
            output.run(context, hidden, projection, residual)
            post = np.empty_like(hidden)
            post_norm.run(residual, post)
            layer_output = np.empty_like(hidden)
            mlp_output = None if self.skip_unused_output_copies else np.empty_like(hidden)
            mlp.run(post, residual, mlp_output, layer_output)
            hidden = layer_output
        return caches

    def run_device(
        self,
        embeddings: np.ndarray,
        valid_mask: np.ndarray,
        cosine: np.ndarray | None,
        sine: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Run the native prefix cascade on one CUDA stream, then download KV."""
        return self._run_device(embeddings, valid_mask, cosine, sine, return_device=False)

    def run_device_kv(
        self,
        embeddings: np.ndarray,
        valid_mask: np.ndarray,
        cosine: np.ndarray | None,
        sine: np.ndarray | None,
        *,
        prepare_only: bool = False,
    ):
        """Return synchronized device KV tensors for an expert D2D handoff."""
        return self._run_device(
            embeddings, valid_mask, cosine, sine, return_device=True, prepare_only=prepare_only
        )

    def _run_device(
        self,
        embeddings: np.ndarray,
        valid_mask: np.ndarray,
        cosine: np.ndarray | None,
        sine: np.ndarray | None,
        *,
        return_device: bool,
        prepare_only: bool = False,
    ):
        import torch

        device_input = isinstance(embeddings, torch.Tensor)
        dtype = torch.uint16 if device_input else np.uint16
        if (
            embeddings.shape != (1, self.prefix_tokens, 2048)
            or embeddings.dtype != dtype
            or (
                device_input
                and (str(embeddings.device) != self.device or not embeddings.is_contiguous())
            )
            or valid_mask.shape != (self.prefix_tokens,)
            or valid_mask.dtype != np.uint8
            or np.any(valid_mask > 1)
        ):
            raise ValueError("Dynamic PI0.5 device prefix input geometry differs")
        if self.generated_rope:
            if cosine is not None or sine is not None:
                raise ValueError("Generated PI0.5 prefix RoPE takes no external table")
        elif (
            cosine is None
            or sine is None
            or cosine.shape != (1, self.prefix_tokens, 256)
            or cosine.dtype != np.uint16
            or sine.shape != cosine.shape
            or sine.dtype != np.uint16
        ):
            raise ValueError("Dynamic PI0.5 device prefix RoPE geometry differs")

        valid = np.ascontiguousarray(valid_mask)
        if self.fa2:
            validate_fa2_mask(valid, self.prefix_tokens)
        cache_key = valid.tobytes() if self.cache_layout and self.generated_rope else None
        layout_cached = cache_key is not None and cache_key == self._layout_cache_key
        error = ctypes.create_string_buffer(2048)
        if layout_cached:
            self.layout_cache_hits += 1
        else:
            # Invalidate before changing any stable buffer: a failed upload
            # must not leave the previous mask marked as reusable.
            self._layout_cache_key = None
            positions = np.empty(self.prefix_tokens, np.int32)
            suffix_positions = np.empty(10, np.int32)
            attention_mask = np.empty((self.prefix_tokens, self.prefix_tokens), np.float32)
            suffix_mask = np.empty((10, (self.prefix_tokens + 10)), np.float32)
            generate = self.layout_library.pi05_libero_prefix_layout_generate
            generate.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
            generate.restype = ctypes.c_int
            status = generate(
                valid.ctypes.data,
                positions.ctypes.data,
                suffix_positions.ctypes.data,
                attention_mask.ctypes.data,
                suffix_mask.ctypes.data,
                error,
                len(error),
            )
            if status:
                raise RuntimeError(f"Native PI0.5 prefix layout: {error.value.decode()}")
            if self.generated_rope:
                if np.any(positions < -1) or np.any(positions >= 1024):
                    raise ValueError("PI0.5 prefix position exceeds native RoPE table")
                indices = np.abs(positions)
                cosine = np.ascontiguousarray(self.rope_cosine[indices][None, ...])
                sine = np.ascontiguousarray(self.rope_sine[indices][None, ...])
                sine[0, positions < 0] ^= np.uint16(0x8000)

        if not self.has_device_path():
            raise RuntimeError("PI0.5 native bundle lacks full device prefix ABI")

        stream = torch.cuda.current_stream(self.device).cuda_stream

        def gpu(array: np.ndarray):
            if isinstance(array, torch.Tensor):
                return array
            return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

        def invoke(stage: Stage, symbol: str, *pointers):
            function = getattr(stage.native, symbol)
            function.argtypes = [ctypes.c_void_p] * (len(pointers) + 3) + [ctypes.c_size_t]
            function.restype = ctypes.c_int
            error.value = b""
            result = function(stage.handle, *pointers, stream, error, len(error))
            if result:
                raise RuntimeError(f"PI0.5 {symbol}: {result} {error.value.decode()}")

        if layout_cached:
            layout_device = self._layout_cache_device
        else:
            layout_device = (gpu(attention_mask), gpu(cosine), gpu(sine))
            if cache_key is not None:
                if self._layout_cache_device is None:
                    self._layout_cache_device = layout_device
                else:
                    for destination, value in zip(
                        self._layout_cache_device, layout_device, strict=True
                    ):
                        destination.copy_(value)
                layout_device = self._layout_cache_device
                self._layout_cache_key = cache_key
                self.layout_cache_misses += 1
        incoming = (*layout_device, gpu(embeddings))
        if self.use_graph:
            if self._graph_inputs is None:
                self._graph_inputs = incoming
            else:
                for destination, value in zip(self._graph_inputs, incoming, strict=True):
                    if cache_key is not None and destination is value:
                        continue
                    destination.copy_(value)
            mask_d, cos_d, sin_d, hidden = self._graph_inputs
        else:
            mask_d, cos_d, sin_d, hidden = incoming

        if prepare_only and self.graph is not None:
            if not self.use_graph or not return_device:
                raise ValueError("Preparing a combined graph requires device prefix Graph")
            return [
                (
                    key.reshape(1, 1, self.prefix_tokens, 256),
                    value.reshape(1, 1, self.prefix_tokens, 256),
                )
                for key, value in self._graph_caches
            ]

        def enqueue_layers():
            current_hidden = hidden
            caches = []
            # Keep every activation alive until the stream completes: these
            # ctypes launches are invisible to PyTorch's allocator bookkeeping.
            live = [mask_d, cos_d, sin_d, current_hidden]
            for index, (first_norm, qkv, attention, output, post_norm, mlp) in enumerate(
                self.layers
            ):
                norm = torch.empty_like(current_hidden)
                query = torch.empty_like(current_hidden)
                key = torch.empty(
                    (1, self.prefix_tokens, 256), dtype=torch.uint16, device=self.device
                )
                value = torch.empty_like(key)
                rotated = torch.empty_like(current_hidden)
                cache_key = torch.empty_like(key)
                cache_value = torch.empty_like(key)
                invoke(
                    first_norm,
                    "pi05_prefix_norm_run_device",
                    current_hidden.data_ptr(),
                    norm.data_ptr(),
                )
                if self.fused_qkv_rope:
                    invoke(
                        qkv,
                        "pi05_prefix_qkv_run_rope_device",
                        norm.data_ptr(),
                        cos_d.data_ptr(),
                        sin_d.data_ptr(),
                        rotated.data_ptr(),
                        cache_key.data_ptr(),
                        cache_value.data_ptr(),
                    )
                else:
                    invoke(
                        qkv,
                        "pi05_prefix_qkv_run_device",
                        norm.data_ptr(),
                        query.data_ptr(),
                        key.data_ptr(),
                        value.data_ptr(),
                    )
                    invoke(
                        self.rope,
                        "pi05_prefix_rope_run_device",
                        query.data_ptr(),
                        key.data_ptr(),
                        value.data_ptr(),
                        cos_d.data_ptr(),
                        sin_d.data_ptr(),
                        rotated.data_ptr(),
                        cache_key.data_ptr(),
                        cache_value.data_ptr(),
                    )
                caches.append((cache_key, cache_value))
                live.extend((norm, query, key, value, rotated, cache_key, cache_value))
                if index == len(self.layers) - 1:
                    break
                context = torch.empty_like(current_hidden)
                residual = torch.empty_like(current_hidden)
                post = torch.empty_like(current_hidden)
                next_hidden = torch.empty_like(current_hidden)
                invoke(
                    attention,
                    "pi05_prefix_attention_run_device",
                    rotated.data_ptr(),
                    cache_key.data_ptr(),
                    cache_value.data_ptr(),
                    mask_d.data_ptr(),
                    context.data_ptr(),
                )
                invoke(
                    output,
                    "pi05_prefix_attention_output_run_device",
                    context.data_ptr(),
                    current_hidden.data_ptr(),
                    None,
                    residual.data_ptr(),
                )
                if self.fused_mlp_norm:
                    invoke(
                        mlp,
                        "pi05_prefix_mlp_run_norm_device",
                        residual.data_ptr(),
                        next_hidden.data_ptr(),
                    )
                else:
                    invoke(
                        post_norm,
                        "pi05_prefix_norm_run_device",
                        residual.data_ptr(),
                        post.data_ptr(),
                    )
                    invoke(
                        mlp,
                        "pi05_prefix_mlp_run_device",
                        post.data_ptr(),
                        residual.data_ptr(),
                        None,
                        next_hidden.data_ptr(),
                    )
                live.extend((context, residual, post, next_hidden))
                current_hidden = next_hidden
            return caches, live

        try:
            if not self.use_graph:
                caches, live = enqueue_layers()
            elif self.graph is None:
                # Capture on a dedicated stream; native handles follow the
                # caller stream through invoke() above.
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                stream = capture_stream.cuda_stream
                with torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        enqueue_layers()
                capture_stream.synchronize()
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=capture_stream):
                    caches, live = enqueue_layers()
                self._graph_caches, self._graph_live = caches, live
                self.graph = graph
                self.graph.replay()
            else:
                self.graph.replay()
                caches = self._graph_caches
        finally:
            torch.cuda.current_stream(self.device).synchronize()
        if return_device:
            return [
                (
                    key.reshape(1, 1, self.prefix_tokens, 256),
                    value.reshape(1, 1, self.prefix_tokens, 256),
                )
                for key, value in caches
            ]
        return [
            (
                key.cpu().numpy().copy().reshape(1, 1, self.prefix_tokens, 256),
                value.cpu().numpy().copy().reshape(1, 1, self.prefix_tokens, 256),
            )
            for key, value in caches
        ]
