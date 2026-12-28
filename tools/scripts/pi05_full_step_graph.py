"""GPU-resident PI0.5 Euler T10 and SnapFlow N1 paths for candidate serving.

The prefix K/V cache is updated by the caller before every request. This
class captures the fixed-shape suffix, final readout and Euler loop once and
replays it against the current expert cache and a new noise tensor.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

from tools.scripts.pi05_expert_stack_native_parity import F32


def _enqueue(stage, symbol: str, *pointers: int) -> None:
    function = getattr(stage.native, symbol)
    function.argtypes = [ctypes.c_void_p] * (len(pointers) + 2) + [ctypes.c_size_t]
    function.restype = ctypes.c_int
    stage.error.value = b""
    status = function(stage.handle, *pointers, stage.error, len(stage.error))
    if status:
        raise RuntimeError(f"{symbol}: {status} {stage.error.value.decode()}")


class Pi05FullStepGraph:
    """Serialized, fixed-address graph tied to persistent native stage handles."""

    def __init__(
        self,
        conditioning,
        expert,
        final_norm,
        projection,
        *,
        device: str,
        thor_optimized: bool = False,
        diagnostic_nfe: int | None = None,
    ):
        import torch

        if (
            not device.startswith("cuda:")
            or not torch.cuda.is_available()
            or not expert.has_device_expert()
            or not all(
                hasattr(conditioning.stage.native, symbol)
                for symbol in ("pi05_conditioning_time_embedding", "pi05_conditioning_run_device")
            )
            or not hasattr(final_norm.native, "pi05_adarms_run_device")
            or not hasattr(projection.native, "pi05_action_projection_run_device")
        ):
            raise ValueError("PI0.5 full-step Graph requires the complete device ABI")
        self.torch = torch
        self.device = device
        self.thor_optimized = thor_optimized
        self.cache_layout = os.environ.get("PI05_PORT_LAYOUT_CACHE") == "1"
        self._positions_cache_key = None
        self.conditioning = conditioning
        self.snapflow = getattr(conditioning, "snapflow", False)
        if diagnostic_nfe is not None and (
            type(diagnostic_nfe) is not int
            or diagnostic_nfe != 1
            or self.snapflow
            or not thor_optimized
        ):
            raise ValueError("PI0.5 diagnostic NFE requires a Thor teacher and NFE=1")
        self.diagnostic_nfe = diagnostic_nfe
        self.steps = 1 if self.snapflow or diagnostic_nfe == 1 else 10
        self.expert = expert
        self.final_norm = final_norm
        self.projection = projection
        self.stream = torch.cuda.Stream(device=device)
        self.buffers = expert.device_buffers()
        self.initial = torch.empty((1, 10, 32), dtype=torch.float32, device=device)
        self.action = torch.empty((1, 10, 1024), dtype=torch.float32, device=device)
        self.modulation = torch.empty((3072,), dtype=torch.float32, device=device)
        self.normalized = torch.empty((1, 10, 1024), dtype=torch.uint16, device=device)
        self.gate = torch.empty((1, 1, 1024), dtype=torch.uint16, device=device)
        self.velocity = torch.empty((1, 10, 32), dtype=torch.float32, device=device)
        self.updated = torch.empty_like(self.initial) if self.snapflow else None
        self.dt = torch.tensor(
            -1.0 if diagnostic_nfe == 1 else -0.1, dtype=torch.float32, device=device
        )
        self.time_table = self._time_table()
        self.cached_modulations = None
        self.cached_final = None
        self.cached_conditions = None
        # ABI availability alone must not enable Thor optimizations on SM89.
        self.cache_conditioning = (
            thor_optimized
            and hasattr(expert, "layers")
            and hasattr(final_norm.native, "pi05_adarms_prepare_device")
            and hasattr(conditioning.stage.native, "pi05_conditioning_apply_device")
        )
        self.graph = None
        self.combined_graph = None
        self._combined_children = None
        self.result = None

    def _time_table(self):
        torch = self.torch
        function = self.conditioning.stage.native.pi05_conditioning_time_embedding
        function.argtypes = [ctypes.c_float, F32, ctypes.c_void_p, ctypes.c_size_t]
        function.restype = ctypes.c_int
        values = np.empty((self.steps, 1024), np.float32)
        time = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        for index in range(self.steps):
            self.conditioning.stage.error.value = b""
            status = function(
                np.float32(time.item()),
                values[index],
                self.conditioning.stage.error,
                len(self.conditioning.stage.error),
            )
            if status:
                raise RuntimeError(
                    "PI0.5 full-step time embedding: "
                    + self.conditioning.stage.error.value.decode()
                )
            time += self.dt
        return torch.from_numpy(values).to(self.device)

    def _enqueue_steps(self):
        torch = self.torch
        x = self.initial
        for index in range(self.steps):
            if self.cached_modulations is not None:
                _enqueue(
                    self.conditioning.stage,
                    "pi05_conditioning_apply_device",
                    x.data_ptr(),
                    self.action.data_ptr(),
                    self.stream.cuda_stream,
                )
            else:
                _enqueue(
                    self.conditioning.stage,
                    "pi05_conditioning_run_device",
                    x.data_ptr(),
                    self.time_table[index].data_ptr(),
                    self.action.data_ptr(),
                    self.buffers["condition"].data_ptr(),
                    self.stream.cuda_stream,
                )
            if self.snapflow and self.cached_modulations is None:
                _enqueue(
                    self.conditioning.stage,
                    "pi05_conditioning_add_target_device",
                    self.buffers["condition"].data_ptr(),
                    self.conditioning.target_condition_device.data_ptr(),
                    self.stream.cuda_stream,
                )
            self.buffers["hidden"][0].copy_(self.action.to(torch.bfloat16).view(torch.uint16))
            if self.cached_modulations is None:
                hidden = self.expert.enqueue_device_buffers(self.buffers)
                _enqueue(
                    self.final_norm,
                    "pi05_adarms_run_device",
                    hidden.data_ptr(),
                    self.buffers["condition"].data_ptr(),
                    self.modulation.data_ptr(),
                    self.normalized.data_ptr(),
                    self.gate.data_ptr(),
                    self.stream.cuda_stream,
                )
            else:
                hidden = self.expert.enqueue_device_buffers(
                    self.buffers, modulations=self.cached_modulations[index]
                )
                _enqueue(
                    self.final_norm,
                    "pi05_adarms_apply_device",
                    hidden.data_ptr(),
                    self.cached_final[index].data_ptr(),
                    self.normalized.data_ptr(),
                    self.gate.data_ptr(),
                    self.stream.cuda_stream,
                )
            _enqueue(
                self.projection,
                "pi05_action_projection_run_device",
                self.normalized.data_ptr(),
                self.velocity.data_ptr(),
                self.stream.cuda_stream,
            )
            if self.snapflow:
                _enqueue(
                    self.conditioning.stage,
                    "pi05_snapflow_update_device",
                    x.data_ptr(),
                    self.velocity.data_ptr(),
                    self.updated.data_ptr(),
                    self.stream.cuda_stream,
                )
                x = self.updated
            else:
                x = x + self.dt * self.velocity
        return x

    def _prepare_conditions(self):
        """Cache time-only affine vectors, retaining the original FP32 GEMMs."""
        torch = self.torch
        conditions = torch.empty((self.steps, 1024), device=self.device)
        mods = torch.empty((self.steps, len(self.expert.layers), 2, 3072), device=self.device)
        finals = torch.empty((self.steps, 3072), device=self.device)
        for step in range(self.steps):
            condition = conditions[step]
            _enqueue(
                self.conditioning.stage,
                "pi05_conditioning_prepare_device",
                self.time_table[step].data_ptr(),
                condition.data_ptr(),
                self.stream.cuda_stream,
            )
            if self.snapflow:
                _enqueue(
                    self.conditioning.stage,
                    "pi05_conditioning_add_target_device",
                    condition.data_ptr(),
                    self.conditioning.target_condition_device.data_ptr(),
                    self.stream.cuda_stream,
                )
            for index, layer in enumerate(self.expert.layers):
                for which in range(2):
                    _enqueue(
                        layer[which],
                        "pi05_adarms_prepare_device",
                        condition.data_ptr(),
                        mods[step, index, which].data_ptr(),
                        self.stream.cuda_stream,
                    )
            _enqueue(
                self.final_norm,
                "pi05_adarms_prepare_device",
                condition.data_ptr(),
                finals[step].data_ptr(),
                self.stream.cuda_stream,
            )
        self.stream.synchronize()
        self.cached_conditions, self.cached_modulations, self.cached_final = (
            conditions,
            mods,
            finals,
        )

    def run(self, noise, *, prefix=None, context=None):
        torch = self.torch
        if prefix is not None and not self.thor_optimized:
            raise ValueError("Combined Pi05 graph requires Thor execution")
        if (
            not self.expert.context_ready
            or not isinstance(noise, torch.Tensor)
            or noise.device != torch.device(self.device)
            or noise.dtype != torch.float32
            or tuple(noise.shape) != (1, 10, 32)
            or self.expert.positions.shape != (10,)
            or self.expert.positions.dtype != np.int32
        ):
            raise ValueError("PI0.5 full-step Graph context or noise differs")
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.initial.copy_(noise)
            positions_key = (
                (self.expert.positions.tobytes(), self.buffers["positions"].data_ptr())
                if self.cache_layout
                else None
            )
            if not self.cache_layout or positions_key != self._positions_cache_key:
                self._positions_cache_key = None
                self.buffers["positions"].copy_(
                    torch.from_numpy(self.expert.positions.copy()).to(self.device)
                )
                if self.cache_layout:
                    self._positions_cache_key = positions_key
            if self.graph is None:
                if self.cache_conditioning:
                    self._prepare_conditions()
                for _ in range(3):
                    self._enqueue_steps()
                self.stream.synchronize()
                graph = (
                    torch.cuda.CUDAGraph(keep_graph=True)
                    if self.thor_optimized
                    else torch.cuda.CUDAGraph()
                )
                with torch.cuda.graph(graph, stream=self.stream):
                    result = self._enqueue_steps()
                self.graph = graph
                self.result = result
            if prefix is None:
                self.graph.replay()
            else:
                if prefix.graph is None or context is None:
                    raise ValueError("Combined Pi05 graph requires initialized Prefix Graph/KV")
                children = (prefix.graph, self.graph)
                if self._combined_children != children:
                    self._clear_combined()
                if self.combined_graph is None:
                    transfer = None
                    if not getattr(self.expert, "prefix_bound", False):
                        transfer = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(transfer, stream=self.stream):
                            self.expert.enqueue_prefix_device(context)
                    native = self.conditioning.stage.native
                    create = native.pi05_policy_graph_create
                    create.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
                    create.restype = ctypes.c_int
                    handle = ctypes.c_void_p()
                    error = ctypes.create_string_buffer(2048)
                    status = create(
                        self.conditioning.stage.handle,
                        prefix.graph.raw_cuda_graph(),
                        transfer.raw_cuda_graph() if transfer is not None else None,
                        self.graph.raw_cuda_graph(),
                        ctypes.byref(handle),
                        error,
                        len(error),
                    )
                    if status:
                        raise RuntimeError(f"Pi05 combined graph: {error.value.decode()}")
                    self.combined_graph = handle
                    self._combined_children = children
                run = self.conditioning.stage.native.pi05_policy_graph_run
                run.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
                run.restype = ctypes.c_int
                error = ctypes.create_string_buffer(2048)
                if run(self.combined_graph, self.stream.cuda_stream, error, len(error)):
                    raise RuntimeError(f"Pi05 combined replay: {error.value.decode()}")
        self.stream.synchronize()
        return self.result

    def _clear_combined(self) -> None:
        if self.combined_graph is not None:
            destroy = self.conditioning.stage.native.pi05_policy_graph_destroy
            destroy.argtypes = [ctypes.c_void_p]
            destroy.restype = None
            destroy(self.combined_graph)
        self.combined_graph = None
        self._combined_children = None

    def close(self) -> None:
        self._clear_combined()
        self.graph = None
        self.result = None
