"""Persistent native PI0.5 expert diagnostic with official fixed-prefix KV."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from tools.scripts.pi05_expert_stack_native_parity import (
    BASE,
    F32,
    I32,
    U16,
    Stage,
    bits,
)
from dexinf.models.pi05.building.inference_weights import verify_candidate
from dexinf.models.pi05.building.verify_conversion import verify_conversion
from dexinf.artifacts import hash_file as sha256


class NativeExpertStack:
    """Reuse native layer handles across multiple suffix inputs.

    The fixed prefix KV, attention mask and rotary values come from one
    official PyTorch fixture. This class is diagnostic and does not produce
    a deployable PI0.5 bundle.
    """

    def __init__(
        self,
        raw: Path | None,
        converted: Path,
        openpi: Path | None,
        fixture: Path | None,
        fixture_report: Path | None,
        library_dir: Path,
        *,
        device: str,
        generated_rope: bool = False,
        generated_layout: bool = False,
        prefix_valid_mask: np.ndarray | None = None,
        native_prefix_trace: Path | None = None,
        native_prefix_report: Path | None = None,
        prefix_fixture: Path | None = None,
        prefix_fixture_report: Path | None = None,
        candidate_root: Path | None = None,
    ):
        import torch
        from safetensors import safe_open

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("Native PI0.5 expert requires CUDA")
        from dexinf.models.pi05.building.native_geometry import prefix_tokens

        self.prefix_tokens = prefix_tokens(library_dir)
        self.device = device
        self.native_device = int(device.split(":", 1)[1])
        self.generated_rope = generated_rope
        self.generated_layout = generated_layout
        self.cache_layout = os.environ.get("PI05_PORT_LAYOUT_CACHE") == "1"
        self._layout_cache_key = None
        self._layout_cache_positions = None
        self.layout_cache_hits = 0
        self.layout_cache_misses = 0
        candidate_mode = candidate_root is not None
        self.context_ready = not candidate_mode
        if candidate_mode:
            if (
                not generated_rope
                or not generated_layout
                or any(
                    value is not None
                    for value in (
                        raw,
                        openpi,
                        fixture,
                        fixture_report,
                        prefix_valid_mask,
                        native_prefix_trace,
                        native_prefix_report,
                        prefix_fixture,
                        prefix_fixture_report,
                    )
                )
            ):
                raise ValueError("PI0.5 bundle expert requires generated layout and no fixture")
            manifest = verify_candidate(candidate_root)
            if (
                sha256(converted / "model.safetensors")
                != manifest["files"]["weights.safetensors"]["sha256"]
            ):
                raise ValueError("PI0.5 runtime weight view differs from candidate")
            self.source_model_sha256 = manifest["source_model_sha256"]
            self.effective_weight_sha256 = manifest["effective_weight_sha256"]
            self.fixture_report_sha256 = None
            self.fixture_trace_sha256 = None
            arrays = {
                "suffix_positions": np.zeros((1, 10), np.int64),
                "layer0_attention_mask": np.zeros(
                    (1, 1, 10, (self.prefix_tokens + 10)), np.float32
                ),
                "layer0_rope_cos_bf16_bits": np.zeros((1, 10, 256), np.uint16),
                "layer0_rope_sin_bf16_bits": np.zeros((1, 10, 256), np.uint16),
            }
            for index in range(18):
                for kind in ("key", "value"):
                    arrays[f"expert_layer{index:02d}_prefix_{kind}_bf16_bits"] = np.zeros(
                        (1, 1, self.prefix_tokens, 256), np.uint16
                    )
        else:
            conversion = verify_conversion(raw, converted, openpi)
            meta = json.loads(fixture_report.read_text())
            if (
                meta.get("scope") != "pi05-expert-stack-official-pytorch-fixture-only"
                or meta.get("trace_sha256") != sha256(fixture)
                or meta.get("captured_expert_layers") != 18
                or meta.get("effective_weight_sha256")
                != conversion["inference_weight_identity"]["effective_weight_sha256"]
            ):
                raise ValueError("Native expert fixture identity differs")
            self.source_model_sha256 = conversion["source_model_sha256"]
            self.effective_weight_sha256 = conversion["inference_weight_identity"][
                "effective_weight_sha256"
            ]
            self.fixture_report_sha256 = sha256(fixture_report)
            self.fixture_trace_sha256 = sha256(fixture)
            with np.load(fixture, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
        prefix_inputs = (
            native_prefix_trace,
            native_prefix_report,
            prefix_fixture,
            prefix_fixture_report,
        )
        if candidate_mode:
            self.prefix_kv_source = "uninitialized"
            self.prefix_kv_trace_sha256 = None
            self.prefix_kv_report_sha256 = None
            self.prefix_fixture_sha256 = None
        elif any(value is not None for value in prefix_inputs):
            if any(value is None for value in prefix_inputs):
                raise ValueError("Native PI0.5 prefix KV requires all four source files")
            prefix_meta = json.loads(prefix_fixture_report.read_text())
            native_meta = json.loads(native_prefix_report.read_text())
            if (
                prefix_meta.get("trace_sha256") != sha256(prefix_fixture)
                or prefix_meta.get("observation_fixture_sha256") != meta.get("fixture_sha256")
                or prefix_meta.get("source_model_sha256") != conversion["source_model_sha256"]
                or prefix_meta.get("effective_weight_sha256") != self.effective_weight_sha256
                or native_meta.get("trace_sha256") != sha256(native_prefix_trace)
                or native_meta.get("fixture_sha256") != sha256(prefix_fixture)
                or native_meta.get("effective_weight_sha256") != self.effective_weight_sha256
                or native_meta.get("input_mode") != "native_cascade"
                or native_meta.get("layers") != 18
            ):
                raise ValueError("Native PI0.5 prefix KV source identity differs")
            with (
                np.load(prefix_fixture, allow_pickle=False) as official,
                np.load(native_prefix_trace, allow_pickle=False) as candidate,
            ):
                if not np.array_equal(official["prefix_mask"], arrays["prefix_mask"]):
                    raise ValueError("Native PI0.5 prefix mask differs from expert fixture")
                for index in range(18):
                    for kind in ("key", "value"):
                        fixture_name = f"expert_layer{index:02d}_prefix_{kind}_bf16_bits"
                        stack_name = f"layer_{index:02d}_cache_{kind}"
                        if not np.array_equal(official[stack_name], arrays[fixture_name]):
                            raise ValueError(f"Official PI0.5 prefix KV differs at {index} {kind}")
                        arrays[fixture_name] = np.ascontiguousarray(candidate[stack_name])
            self.prefix_kv_source = "native_cascade"
            self.prefix_kv_trace_sha256 = sha256(native_prefix_trace)
            self.prefix_kv_report_sha256 = sha256(native_prefix_report)
            self.prefix_fixture_sha256 = sha256(prefix_fixture)
        else:
            self.prefix_kv_source = "official_fixture"
            self.prefix_kv_trace_sha256 = None
            self.prefix_kv_report_sha256 = None
            self.prefix_fixture_sha256 = None
        for index in range(18):
            for kind in ("key", "value"):
                key = f"expert_layer{index:02d}_prefix_{kind}_bf16_bits"
                value = arrays[key]
                if value.shape != (1, 1, self.prefix_tokens, 256) or value.dtype != np.uint16:
                    raise ValueError(f"Native prefix KV shape differs: {key}")
        positions = arrays["suffix_positions"]
        mask = arrays["layer0_attention_mask"]
        cos = arrays["layer0_rope_cos_bf16_bits"]
        sin = arrays["layer0_rope_sin_bf16_bits"]
        if (
            positions.shape != (1, 10)
            or positions.dtype != np.int64
            or mask.shape != (1, 1, 10, (self.prefix_tokens + 10))
            or mask.dtype != np.float32
            or cos.shape != (1, 10, 256)
            or cos.dtype != np.uint16
            or sin.shape != cos.shape
            or sin.dtype != np.uint16
        ):
            raise ValueError("Native prefix attention/rotary fixture shape differs")
        self.positions = np.ascontiguousarray(positions.reshape(10), dtype=np.int32)
        if int(self.positions.min()) < 0 or int(self.positions.max()) >= 1024:
            raise ValueError("Native fixture rotary position exceeds table")
        attention_mask = np.ascontiguousarray(mask.reshape(10, (self.prefix_tokens + 10)))
        if generated_layout:
            layout_library = library_dir / "libpi05-prefix-layout.so"
            self.layout_library = ctypes.CDLL(str(layout_library.resolve(strict=True)))
            generate = self.layout_library.pi05_libero_prefix_layout_generate
            generate.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
            generate.restype = ctypes.c_int
            if not candidate_mode:
                if (
                    prefix_valid_mask is None
                    or prefix_valid_mask.shape != (self.prefix_tokens,)
                    or prefix_valid_mask.dtype != np.uint8
                    or np.any(prefix_valid_mask > 1)
                ):
                    raise ValueError("Native PI0.5 layout requires a binary 968-token mask")
                prefix_mask = np.ascontiguousarray(prefix_valid_mask)
                if not np.array_equal(
                    prefix_mask, arrays["prefix_mask"].reshape(self.prefix_tokens)
                ):
                    raise ValueError("Current PI0.5 prefix mask differs from official fixture")
                prefix_positions = np.empty(self.prefix_tokens, dtype=np.int32)
                generated_positions = np.empty(10, dtype=np.int32)
                prefix_attention = np.empty(
                    (self.prefix_tokens, self.prefix_tokens), dtype=np.float32
                )
                generated_attention = np.empty((10, (self.prefix_tokens + 10)), dtype=np.float32)
                error = ctypes.create_string_buffer(2048)
                status = generate(
                    prefix_mask.ctypes.data,
                    prefix_positions.ctypes.data,
                    generated_positions.ctypes.data,
                    prefix_attention.ctypes.data,
                    generated_attention.ctypes.data,
                    error,
                    len(error),
                )
                if (
                    status
                    or not np.array_equal(
                        prefix_positions, arrays["prefix_positions"].reshape(self.prefix_tokens)
                    )
                    or not np.array_equal(generated_positions, self.positions)
                    or not np.array_equal(generated_attention, attention_mask)
                ):
                    raise ValueError("Generated PI0.5 layout differs from official fixture")
                self.positions = generated_positions
                attention_mask = generated_attention
        cosine = np.zeros((1, 1024, 256), dtype=np.uint16)
        sine = np.zeros_like(cosine)
        if not generated_rope:
            cosine[:, self.positions] = cos
            sine[:, self.positions] = sin
        libraries = {
            "adarms": library_dir / "libpi05-adarms-explicit.so",
            "expert_qkv": library_dir / "libpi05-expert-qkv.so",
            "expert_rope": library_dir
            / ("libpi05-expert-rope-generated.so" if generated_rope else "libpi05-expert-rope.so"),
            "expert_attention": library_dir / "libpi05-expert-attention.so",
            "expert_attention_output": library_dir / "libpi05-expert-attention-output.so",
            "expert_mlp": library_dir / "libpi05-expert-mlp.so",
        }
        self.library_sha256 = {name: sha256(path) for name, path in libraries.items()}
        if generated_layout:
            self.library_sha256["prefix_layout"] = sha256(layout_library)
        self.handles = []
        self._device_buffers = None
        self._prefix_mask_device = None
        self._expert_graph = None
        self._expert_graph_stream = None

        def stage(name, create_types, run_types, *args, create_symbol=None):
            handle = Stage(
                libraries[name],
                name,
                create_types,
                run_types,
                self.native_device,
                *args,
                create_symbol=create_symbol,
            )
            self.handles.append(handle)
            return handle

        def bf16_weight(reader, name, shape):
            tensor = reader.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(f"Native expert weight differs: {name}")
            return bits(tensor)

        def norm_weights(reader, name):
            weight = reader.get_tensor(name + ".weight").float()
            bias = reader.get_tensor(name + ".bias").float()
            if tuple(weight.shape) != (3072, 1024) or tuple(bias.shape) != (3072,):
                raise ValueError(f"Native expert AdaRMS differs: {name}")
            return np.ascontiguousarray(weight.numpy()), np.ascontiguousarray(bias.numpy())

        self.layers = []
        try:
            if generated_rope:
                generated_cos = np.empty((1024, 256), dtype=np.uint16)
                generated_sin = np.empty_like(generated_cos)
                generate = ctypes.CDLL(
                    str(libraries["expert_rope"].resolve(strict=True))
                ).pi05_expert_rope_generate_table
                generate.argtypes = [ctypes.c_int, U16, U16, ctypes.c_void_p, ctypes.c_size_t]
                generate.restype = ctypes.c_int
                error = ctypes.create_string_buffer(2048)
                status = generate(1024, generated_cos, generated_sin, error, len(error))
                if status or (
                    not candidate_mode
                    and (
                        not np.array_equal(generated_cos[self.positions], cos[0])
                        or not np.array_equal(generated_sin[self.positions], sin[0])
                    )
                ):
                    raise ValueError("Generated PI0.5 expert RoPE differs from official fixture")
                self.rope = stage(
                    "expert_rope",
                    [ctypes.c_int],
                    [U16, U16, I32, U16, U16],
                    1024,
                    create_symbol="pi05_expert_rope_create_generated",
                )
            else:
                self.rope = stage(
                    "expert_rope",
                    [ctypes.c_int, U16, U16],
                    [U16, U16, I32, U16, U16],
                    1024,
                    cosine,
                    sine,
                )
            with safe_open(converted / "model.safetensors", framework="pt", device="cpu") as reader:
                for index in range(18):
                    base = f"{BASE}.layers.{index}"
                    iw, ib = norm_weights(reader, f"{base}.input_layernorm.dense")
                    pw, pb = norm_weights(reader, f"{base}.post_attention_layernorm.dense")
                    input_norm = stage(
                        "adarms",
                        [F32, F32, ctypes.c_float],
                        [U16, F32, F32, U16, U16],
                        iw,
                        ib,
                        np.float32(1e-6),
                    )
                    post_norm = stage(
                        "adarms",
                        [F32, F32, ctypes.c_float],
                        [U16, F32, F32, U16, U16],
                        pw,
                        pb,
                        np.float32(1e-6),
                    )
                    qkv = stage(
                        "expert_qkv",
                        [U16, U16, U16],
                        [U16, U16, U16, U16],
                        *[
                            bf16_weight(
                                reader, f"{base}.self_attn.{name}_proj.weight", (width, 1024)
                            )
                            for name, width in (("q", 2048), ("k", 256), ("v", 256))
                        ],
                    )
                    attention = stage(
                        "expert_attention",
                        [U16, U16, F32],
                        [U16, U16, U16, U16],
                        arrays[f"expert_layer{index:02d}_prefix_key_bf16_bits"],
                        arrays[f"expert_layer{index:02d}_prefix_value_bf16_bits"],
                        attention_mask,
                    )
                    output = stage(
                        "expert_attention_output",
                        [U16],
                        [U16, U16, U16, U16, U16],
                        bf16_weight(reader, f"{base}.self_attn.o_proj.weight", (1024, 2048)),
                    )
                    mlp = stage(
                        "expert_mlp",
                        [U16, U16, U16],
                        [U16, U16, U16, U16, U16],
                        bf16_weight(reader, f"{base}.mlp.gate_proj.weight", (4096, 1024)),
                        bf16_weight(reader, f"{base}.mlp.up_proj.weight", (4096, 1024)),
                        bf16_weight(reader, f"{base}.mlp.down_proj.weight", (1024, 4096)),
                    )
                    self.layers.append((input_norm, post_norm, qkv, attention, output, mlp))
        except BaseException:
            self.close()
            raise

    def close(self):
        # A captured graph references the stage handles and persistent tensors.
        self._expert_graph = None
        self._expert_graph_stream = None
        self._device_buffers = None
        for handle in reversed(self.handles):
            handle.close()
        self.handles.clear()
        self._bound_prefix_key_values = None
        self._prefix_mask_device = None
        self._layout_cache_key = self._layout_cache_positions = None

    def update_prefix(
        self, prefix_key_values: list[tuple[np.ndarray, np.ndarray]], prefix_valid_mask: np.ndarray
    ) -> None:
        """Install a fresh observation's prefix KV and attention layout.

        The caller owns synchronization: this method and run() cannot overlap.
        Native-generated RoPE/layout are required because fixture tables and
        positions cannot safely be reused for a different prompt.
        """
        if not self.generated_rope or not self.generated_layout:
            raise ValueError("Dynamic PI0.5 prefix requires generated RoPE and layout")
        if (
            len(prefix_key_values) != 18
            or prefix_valid_mask.shape != (self.prefix_tokens,)
            or prefix_valid_mask.dtype != np.uint8
            or np.any(prefix_valid_mask > 1)
        ):
            raise ValueError("Dynamic PI0.5 prefix shape or mask differs")
        for key, value in prefix_key_values:
            if any(
                array.shape != (1, 1, self.prefix_tokens, 256) or array.dtype != np.uint16
                for array in (key, value)
            ):
                raise ValueError("Dynamic PI0.5 K/V tensor shape or dtype differs")
        prefix_positions = np.empty(self.prefix_tokens, dtype=np.int32)
        suffix_positions = np.empty(10, dtype=np.int32)
        prefix_attention = np.empty((self.prefix_tokens, self.prefix_tokens), dtype=np.float32)
        suffix_attention = np.empty((10, (self.prefix_tokens + 10)), dtype=np.float32)
        mask_host = np.ascontiguousarray(prefix_valid_mask)
        error = ctypes.create_string_buffer(2048)
        generate = self.layout_library.pi05_libero_prefix_layout_generate
        status = generate(
            mask_host.ctypes.data,
            prefix_positions.ctypes.data,
            suffix_positions.ctypes.data,
            prefix_attention.ctypes.data,
            suffix_attention.ctypes.data,
            error,
            len(error),
        )
        if status or int(suffix_positions.max()) >= 1024:
            raise ValueError(f"Dynamic PI0.5 layout failed: {error.value.decode()}")
        self.context_ready = False
        for layer, (key, value) in zip(self.layers, prefix_key_values, strict=True):
            attention = layer[3]
            update = attention.native.pi05_expert_attention_update_prefix
            update.argtypes = [ctypes.c_void_p, U16, U16, F32, ctypes.c_void_p, ctypes.c_size_t]
            update.restype = ctypes.c_int
            error.value = b""
            status = update(
                attention.handle,
                np.ascontiguousarray(key),
                np.ascontiguousarray(value),
                suffix_attention,
                error,
                len(error),
            )
            if status:
                raise RuntimeError(f"Dynamic PI0.5 prefix upload: {status} {error.value.decode()}")
        self.positions = suffix_positions
        self.prefix_kv_source = "dynamic_request"
        self.prefix_kv_trace_sha256 = None
        self.prefix_kv_report_sha256 = None
        self.prefix_fixture_sha256 = None
        self.current_prefix_valid_mask_sha256 = hashlib.sha256(mask_host.tobytes()).hexdigest()
        self.context_ready = True

    def has_device_prefix_update(self) -> bool:
        return all(
            hasattr(layer[3].native, "pi05_expert_attention_update_prefix_device")
            for layer in self.layers
        )

    def has_device_expert(self) -> bool:
        """Whether every suffix stage supports caller-stream device tensors."""
        return hasattr(self.rope.native, "pi05_expert_rope_run_device") and all(
            hasattr(stage.native, f"pi05_{stage.stem}_run_device")
            for layer in self.layers
            for stage in layer
        )

    def update_prefix_device(
        self, prefix_key_values, prefix_valid_mask: np.ndarray, *, prepare_only: bool = False
    ) -> bool:
        """Prepare synchronized CUDA prefix KV for the Expert.

        The caller must not overlap this method with run() on the same stack.
        Ordinary execution copies into owned caches. A compatible combined
        graph borrows stable Prefix tensors and retains them until unbound.
        """
        import torch

        self.context_ready = False
        if not self.generated_rope or not self.generated_layout:
            raise ValueError("Dynamic PI0.5 prefix requires generated RoPE and layout")
        if not self.has_device_prefix_update():
            raise RuntimeError("PI0.5 expert bundle lacks device prefix update ABI")
        if (
            len(prefix_key_values) != 18
            or prefix_valid_mask.shape != (self.prefix_tokens,)
            or prefix_valid_mask.dtype != np.uint8
            or np.any(prefix_valid_mask > 1)
        ):
            raise ValueError("Dynamic PI0.5 device prefix shape or mask differs")
        expected_device = torch.device(self.device)
        for key, value in prefix_key_values:
            if any(
                not isinstance(tensor, torch.Tensor)
                or tensor.device != expected_device
                or tensor.dtype != torch.uint16
                or tuple(tensor.shape) != (1, 1, self.prefix_tokens, 256)
                or not tensor.is_contiguous()
                for tensor in (key, value)
            ):
                raise ValueError("Dynamic PI0.5 device K/V geometry differs")
        mask_host = np.ascontiguousarray(prefix_valid_mask)
        cache_key = mask_host.tobytes() if self.cache_layout else None
        layout_cached = cache_key is not None and cache_key == self._layout_cache_key
        stream = torch.cuda.current_stream(self.device)
        if layout_cached:
            suffix_positions = self._layout_cache_positions
        else:
            self._layout_cache_key = None
            suffix_positions = np.empty(10, dtype=np.int32)
            suffix_attention = np.empty((10, (self.prefix_tokens + 10)), dtype=np.float32)
            error = ctypes.create_string_buffer(2048)
            generate = getattr(self.layout_library, "pi05_libero_suffix_layout_generate", None)
            if generate is not None:
                generate.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t]
                generate.restype = ctypes.c_int
                status = generate(
                    mask_host.ctypes.data,
                    suffix_positions.ctypes.data,
                    suffix_attention.ctypes.data,
                    error,
                    len(error),
                )
            else:
                prefix_positions = np.empty(self.prefix_tokens, dtype=np.int32)
                prefix_attention = np.empty(
                    (self.prefix_tokens, self.prefix_tokens), dtype=np.float32
                )
                generate = self.layout_library.pi05_libero_prefix_layout_generate
                status = generate(
                    mask_host.ctypes.data,
                    prefix_positions.ctypes.data,
                    suffix_positions.ctypes.data,
                    prefix_attention.ctypes.data,
                    suffix_attention.ctypes.data,
                    error,
                    len(error),
                )
            if status or int(suffix_positions.max()) >= 1024:
                raise ValueError(f"Dynamic PI0.5 layout failed: {error.value.decode()}")
            mask_device = torch.from_numpy(suffix_attention).to(self.device)
            if getattr(self, "_prefix_mask_device", None) is None:
                self._prefix_mask_device = mask_device
            else:
                self._prefix_mask_device.copy_(mask_device)
        bound = prepare_only and all(
            hasattr(layer[3].native, "pi05_expert_attention_bind_prefix_device")
            for layer in self.layers
        )
        signature = (
            (
                tuple((key.data_ptr(), value.data_ptr()) for key, value in prefix_key_values)
                + (self._prefix_mask_device.data_ptr(),)
            )
            if bound
            else None
        )
        binding_changed = signature != getattr(self, "_bound_prefix_signature", None)
        if binding_changed:
            for layer, (key, value) in zip(self.layers, prefix_key_values, strict=True):
                bind = layer[3].native.pi05_expert_attention_bind_prefix_device
                bind.argtypes = [ctypes.c_void_p] * 4
                bind.restype = ctypes.c_int
                if bind(
                    layer[3].handle,
                    key.data_ptr() if bound else None,
                    value.data_ptr() if bound else None,
                    self._prefix_mask_device.data_ptr() if bound else None,
                ):
                    raise RuntimeError("Pi05 zero-copy Prefix KV binding failed")
            self._bound_prefix_signature = signature
        self._bound_prefix_key_values = tuple(prefix_key_values) if bound else None
        self.prefix_bound = bound
        if not prepare_only:
            try:
                self.enqueue_prefix_device(prefix_key_values)
            finally:
                stream.synchronize()
        self.positions = suffix_positions
        self.prefix_kv_source = "dynamic_request_device"
        self.prefix_kv_trace_sha256 = None
        self.prefix_kv_report_sha256 = None
        self.prefix_fixture_sha256 = None
        self.current_prefix_valid_mask_sha256 = hashlib.sha256(mask_host.tobytes()).hexdigest()
        if cache_key is not None:
            if layout_cached:
                self.layout_cache_hits += 1
            else:
                self._layout_cache_positions = suffix_positions.copy()
                self._layout_cache_key = cache_key
                self.layout_cache_misses += 1
        self.context_ready = True
        return binding_changed

    def enqueue_prefix_device(self, prefix_key_values) -> None:
        """Capture-safe handoff from stable Prefix outputs into expert caches."""
        import torch

        stream = torch.cuda.current_stream(self.device)
        error = ctypes.create_string_buffer(2048)
        for layer, (key, value) in zip(self.layers, prefix_key_values, strict=True):
            attention = layer[3]
            update = attention.native.pi05_expert_attention_update_prefix_device
            update.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
            update.restype = ctypes.c_int
            error.value = b""
            status = update(
                attention.handle,
                key.data_ptr(),
                value.data_ptr(),
                self._prefix_mask_device.data_ptr(),
                stream.cuda_stream,
                error,
                len(error),
            )
            if status:
                raise RuntimeError(
                    f"Dynamic PI0.5 device prefix copy: {status} {error.value.decode()}"
                )

    def run(self, suffix: np.ndarray, condition: np.ndarray) -> np.ndarray:
        import torch

        if not self.context_ready:
            raise RuntimeError("Native PI0.5 prefix update did not complete")
        if (
            suffix.shape != (1, 10, 1024)
            or suffix.dtype != np.float32
            or condition.shape != (1, 1024)
            or condition.dtype != np.float32
            or not np.isfinite(suffix).all()
            or not np.isfinite(condition).all()
        ):
            raise ValueError("Native expert suffix/condition shape or values differ")
        x = bits(torch.from_numpy(suffix.copy()).to(self.device).to(torch.bfloat16))
        condition = np.ascontiguousarray(condition)
        modulation = np.empty(3072, np.float32)
        for input_norm, post_norm, qkv, attention, output, mlp in self.layers:
            normalized = np.empty((1, 10, 1024), np.uint16)
            input_gate = np.empty((1, 1, 1024), np.uint16)
            input_norm.run(x, condition, modulation, normalized, input_gate)
            q = np.empty((1, 10, 2048), np.uint16)
            k = np.empty((1, 10, 256), np.uint16)
            v = np.empty((1, 10, 256), np.uint16)
            qkv.run(normalized, q, k, v)
            rotated_q = np.empty_like(q)
            rotated_k = np.empty_like(k)
            self.rope.run(q, k, self.positions, rotated_q, rotated_k)
            context = np.empty_like(q)
            attention.run(rotated_q, rotated_k, v, context)
            projection = np.empty((1, 10, 1024), np.uint16)
            after_attention = np.empty_like(projection)
            output.run(context, x, input_gate, projection, after_attention)
            post_normalized = np.empty_like(projection)
            post_gate = np.empty((1, 1, 1024), np.uint16)
            post_norm.run(after_attention, condition, modulation, post_normalized, post_gate)
            mlp_output = np.empty_like(projection)
            layer_output = np.empty_like(projection)
            mlp.run(post_normalized, after_attention, post_gate, mlp_output, layer_output)
            x = layer_output
        return x

    def device_buffers(self):
        """Allocate stable expert I/O and scratch addresses for later replay."""
        import torch

        if not self.has_device_expert():
            raise RuntimeError("PI0.5 expert bundle lacks full device stage ABI")
        if self._device_buffers is None:
            hidden_shape = (1, 10, 1024)
            q_shape = (1, 10, 2048)
            kv_shape = (1, 10, 256)

            def bf(shape):
                return torch.empty(shape, dtype=torch.uint16, device=self.device)

            def fp(shape):
                return torch.empty(shape, dtype=torch.float32, device=self.device)

            layers = []
            for _ in self.layers:
                layers.append(
                    {
                        "input_mod": fp((3072,)),
                        "norm": bf(hidden_shape),
                        "input_gate": bf((1024,)),
                        "q": bf(q_shape),
                        "k": bf(kv_shape),
                        "v": bf(kv_shape),
                        "rotated_q": bf(q_shape),
                        "rotated_k": bf(kv_shape),
                        "context": bf(q_shape),
                        "after_attention": bf(hidden_shape),
                        "context_int8": torch.empty(q_shape, dtype=torch.int8, device=self.device),
                        "context_scales": fp((10, 32)),
                        "attn_projection": bf(hidden_shape),
                        "mlp_projection": bf(hidden_shape),
                        "post_mod": fp((3072,)),
                        "post_norm": bf(hidden_shape),
                        "post_gate": bf((1024,)),
                    }
                )
            self._device_buffers = {
                "hidden": [bf(hidden_shape) for _ in range(len(self.layers) + 1)],
                "condition": fp((1, 1024)),
                "positions": torch.empty((10,), dtype=torch.int32, device=self.device),
                "layers": layers,
            }
        return self._device_buffers

    def prepare_device_inputs(self, suffix: np.ndarray, condition: np.ndarray):
        """Copy checked inputs to stable buffers before an ordinary run/replay."""
        import torch

        if (
            suffix.shape != (1, 10, 1024)
            or suffix.dtype != np.float32
            or condition.shape != (1, 1024)
            or condition.dtype != np.float32
            or not np.isfinite(suffix).all()
            or not np.isfinite(condition).all()
            or self.positions.shape != (10,)
            or self.positions.dtype != np.int32
            or np.any(self.positions < 0)
            or np.any(self.positions >= 1024)
        ):
            raise ValueError("Native device expert suffix/condition/positions differ")
        buffers = self.device_buffers()
        buffers["hidden"][0].copy_(
            torch.from_numpy(suffix.copy()).to(self.device).to(torch.bfloat16).view(torch.uint16)
        )
        buffers["condition"].copy_(
            torch.from_numpy(np.ascontiguousarray(condition)).to(self.device)
        )
        buffers["positions"].copy_(torch.from_numpy(self.positions.copy()).to(self.device))
        return buffers

    def enqueue_device_buffers(self, buffers=None, *, modulations=None):
        """Enqueue 18 layers without allocation, download or synchronization.

        The caller owns a single stream, serializes handle use, and keeps this
        stack and its buffers live until stream completion. This is the
        capture-safe core; input copies and output readback are separate.
        """
        import torch

        if not self.context_ready:
            raise RuntimeError("Native PI0.5 prefix update did not complete")
        buffers = self.device_buffers() if buffers is None else buffers
        stream = torch.cuda.current_stream(self.device)
        error = ctypes.create_string_buffer(2048)

        def enqueue(stage, *pointers, symbol=None):
            function = getattr(stage.native, symbol or f"pi05_{stage.stem}_run_device")
            function.argtypes = [ctypes.c_void_p] * (len(pointers) + 3) + [ctypes.c_size_t]
            function.restype = ctypes.c_int
            error.value = b""
            status = function(stage.handle, *pointers, stream.cuda_stream, error, len(error))
            if status:
                raise RuntimeError(
                    f"PI0.5 expert device {stage.stem}: {status} {error.value.decode()}"
                )

        fuse_residuals = modulations is not None and all(
            hasattr(layer[2].native, "pi05_expert_qkv_run_residual_adarms_device")
            and hasattr(layer[4].native, "pi05_expert_attention_output_run_projection_device")
            and hasattr(layer[5].native, "pi05_expert_mlp_run_residual_adarms_device")
            for layer in self.layers
        )
        for index, (input_norm, post_norm, qkv, attention, output, mlp) in enumerate(self.layers):
            layer = buffers["layers"][index]
            x = buffers["hidden"][index]
            next_x = buffers["hidden"][index + 1]
            ptr = lambda name: layer[name].data_ptr()
            fused_qkv = modulations is not None and hasattr(
                qkv.native, "pi05_expert_qkv_run_adarms_device"
            )
            if fuse_residuals and index:
                prior = buffers["layers"][index - 1]
                enqueue(
                    qkv,
                    prior["after_attention"].data_ptr(),
                    prior["mlp_projection"].data_ptr(),
                    prior["post_gate"].data_ptr(),
                    modulations[index, 0].data_ptr(),
                    x.data_ptr(),
                    ptr("q"),
                    ptr("k"),
                    ptr("v"),
                    ptr("input_gate"),
                    symbol="pi05_expert_qkv_run_residual_adarms_device",
                )
            elif fused_qkv:
                enqueue(
                    qkv,
                    x.data_ptr(),
                    modulations[index, 0].data_ptr(),
                    ptr("q"),
                    ptr("k"),
                    ptr("v"),
                    ptr("input_gate"),
                    symbol="pi05_expert_qkv_run_adarms_device",
                )
            elif modulations is None:
                enqueue(
                    input_norm,
                    x.data_ptr(),
                    buffers["condition"].data_ptr(),
                    ptr("input_mod"),
                    ptr("norm"),
                    ptr("input_gate"),
                )
            else:
                enqueue(
                    input_norm,
                    x.data_ptr(),
                    modulations[index, 0].data_ptr(),
                    ptr("norm"),
                    ptr("input_gate"),
                    symbol="pi05_adarms_apply_device",
                )
            if not fused_qkv:
                enqueue(qkv, ptr("norm"), ptr("q"), ptr("k"), ptr("v"))
            enqueue(
                self.rope,
                ptr("q"),
                ptr("k"),
                buffers["positions"].data_ptr(),
                ptr("rotated_q"),
                ptr("rotated_k"),
            )
            tensorcore = hasattr(attention.native, "pi05_expert_attention_run_tensorcore_device")
            if tensorcore:
                enqueue(
                    attention,
                    ptr("rotated_q"),
                    ptr("rotated_k"),
                    ptr("v"),
                    ptr("context_int8") if fuse_residuals else ptr("context"),
                    ptr("context_scales") if fuse_residuals else None,
                    symbol="pi05_expert_attention_run_tensorcore_device",
                )
            else:
                enqueue(attention, ptr("rotated_q"), ptr("rotated_k"), ptr("v"), ptr("context"))
            if fuse_residuals:
                enqueue(
                    output,
                    ptr("context_int8") if tensorcore else ptr("context"),
                    ptr("context_scales") if tensorcore else None,
                    ptr("attn_projection"),
                    symbol="pi05_expert_attention_output_run_projection_device",
                )
                enqueue(
                    mlp,
                    x.data_ptr(),
                    ptr("attn_projection"),
                    ptr("input_gate"),
                    modulations[index, 1].data_ptr(),
                    ptr("after_attention"),
                    ptr("mlp_projection"),
                    ptr("post_gate"),
                    next_x.data_ptr() if index == len(self.layers) - 1 else None,
                    symbol="pi05_expert_mlp_run_residual_adarms_device",
                )
                continue
            enqueue(
                output,
                ptr("context"),
                x.data_ptr(),
                ptr("input_gate"),
                None,
                ptr("after_attention"),
            )
            if modulations is None:
                enqueue(
                    post_norm,
                    ptr("after_attention"),
                    buffers["condition"].data_ptr(),
                    ptr("post_mod"),
                    ptr("post_norm"),
                    ptr("post_gate"),
                )
            else:
                enqueue(
                    post_norm,
                    ptr("after_attention"),
                    modulations[index, 1].data_ptr(),
                    ptr("post_norm"),
                    ptr("post_gate"),
                    symbol="pi05_adarms_apply_device",
                )
            enqueue(
                mlp,
                ptr("post_norm"),
                ptr("after_attention"),
                ptr("post_gate"),
                None,
                next_x.data_ptr(),
            )
        return buffers["hidden"][-1]

    def run_device(self, suffix: np.ndarray, condition: np.ndarray) -> np.ndarray:
        """Run the stable device core and download final BF16 hidden only."""
        import torch

        if not self.context_ready:
            raise RuntimeError("Native PI0.5 prefix update did not complete")
        stream = torch.cuda.current_stream(self.device)
        try:
            with torch.cuda.stream(stream):
                buffers = self.prepare_device_inputs(suffix, condition)
                output = self.enqueue_device_buffers(buffers)
            stream.synchronize()
            return np.ascontiguousarray(output.cpu().numpy())
        except BaseException:
            # Pending kernels may still read stable buffers or temporary
            # input-conversion tensors owned by this frame.
            stream.synchronize()
            raise

    def run_device_graph(self, suffix: np.ndarray, condition: np.ndarray) -> np.ndarray:
        """Replay the fixed-address 18-layer expert graph for one denoising step.

        Input validation, copies, and final download remain outside capture.
        The owner must serialize calls and complete each prefix update first.
        """
        import torch

        if not self.context_ready:
            raise RuntimeError("Native PI0.5 prefix update did not complete")
        if self._expert_graph_stream is None:
            self._expert_graph_stream = torch.cuda.Stream(device=self.device)
        stream = self._expert_graph_stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                buffers = self.prepare_device_inputs(suffix, condition)
                if self._expert_graph is None:
                    for _ in range(3):
                        self.enqueue_device_buffers(buffers)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.enqueue_device_buffers(buffers)
                    self._expert_graph = graph
                self._expert_graph.replay()
            stream.synchronize()
            return np.ascontiguousarray(buffers["hidden"][-1].cpu().numpy())
        except BaseException:
            stream.synchronize()
            raise
