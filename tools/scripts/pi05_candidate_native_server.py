"""Standalone PI0.5 native candidate over a verified inference-weight package.

This Python/ctypes runtime is a correctness and packaging gate. It does not
claim the final dexinf Rust service or any latency target.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from dexinf.artifacts import canonical_digest
from dexinf.models.pi05.reference import CAMERAS, serve, upstream_observation
from dexinf.models.pi05.tokenizer import Pi05Tokenizer
from dexinf.models.pi05.transforms import Pi05LiberoTransforms
from dexinf.models.pi05.vision_torchscript import Pi05TorchscriptVision
from tools.scripts.pi05_conditioning_external import NativeConditioning
from tools.scripts.pi05_diagnostic_trace import record_call, source_hashes
from tools.scripts.pi05_expert_stack_external import NativeExpertStack
from tools.scripts.pi05_expert_stack_native_parity import F32, U16, Stage, bits
from tools.scripts.pi05_full_step_graph import Pi05FullStepGraph
from dexinf.models.pi05.building.inference_weights import verify_candidate
from dexinf.models.pi05.building.native_prefix import NativePrefixStack
from dexinf.models.pi05.building.native_text import NativeTextEmbedding
from dexinf.artifacts import hash_file as sha256


from dexinf.models.pi05.building.native_profile import (
    THOR_FP8_OPTIMIZATION_DEFAULTS,
    thor_fp8_optimization_environment,
    require_cuda_target_device,
    require_native_device,
    require_native_precision,
)


class Pi05CandidateNative:
    def __init__(
        self,
        candidate: Path,
        vision_artifact: Path,
        vision_report: Path,
        native_dir: Path,
        *,
        device: str,
        noise_path: Path | None = None,
        prefix_execution: str = "auto",
        expert_execution: str = "auto",
        vision_engine: Path | None = None,
        quantization: Path | None = None,
    ):
        import torch
        from safetensors import safe_open

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("PI0.5 native candidate requires a named CUDA device")
        self.lock = threading.Lock()
        self.torch = torch
        self.device = device
        if prefix_execution not in ("auto", "host", "device", "device_kv"):
            raise ValueError("PI0.5 prefix execution must be auto, host, device or device_kv")
        from dexinf.models.pi05.candidate_bundle import (
            _verify_native_build_manifest,
            thor_components,
        )

        native_build = _verify_native_build_manifest(native_dir)
        native_prefix_tokens = (native_build or {}).get("geometry", {}).get("prefix_tokens", 968)
        if native_build and native_prefix_tokens not in (968, 522):
            raise ValueError(
                "PI0.5 Python prefix tokens require the default 968-token or 522-token bucket"
            )
        if expert_execution == "auto":
            expert_execution = (
                "full_graph" if (native_build or {}).get("target") == "sm_110" else "host"
            )
        if expert_execution not in ("host", "device", "graph", "full_graph"):
            raise ValueError(
                "PI0.5 expert execution must be auto, host, device, graph or full_graph"
            )
        self.expert_execution = expert_execution
        bundled = thor_components(
            vision_artifact.parent,
            native_dir,
            native_build=native_build,
            vision_engine=vision_engine,
            quantization=quantization,
        )
        vision_engine = bundled["vision_engine"]
        quantization = bundled["quantization"]
        require_native_device(torch, device, native_build)
        precision = require_native_precision(native_dir, native_build)
        from dexinf.models.pi05.building.native_geometry import prefix_tokens

        self.prefix_tokens = prefix_tokens(native_dir)
        if self.prefix_tokens not in (968, 522):
            raise ValueError(
                "PI0.5 prefix tokens require the default 968-token or 522-token native bucket"
            )
        self.prefix522 = self.prefix_tokens == 522
        self.thor_optimized = native_build is not None and native_build["target"] == "sm_110"
        self.thor_fp8_default_profile = self.thor_optimized and precision == "thor_fp8"
        self.optimization_config = {}
        self.vision_backend = "tensorrt" if vision_engine is not None else "torchscript"
        self.quantization_sha256 = None
        self.quantization_scale_source = None
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        manifest = verify_candidate(candidate)
        vision = json.loads(vision_report.read_text())
        if (
            vision.get("scope") != "pi05-torchscript-vision-export-fixed-input-diagnostic"
            or vision.get("source_model_sha256") != manifest["source_model_sha256"]
            or vision.get("vision_sha256") != sha256(vision_artifact)
            or vision.get("bitwise_mismatches") != [0, 0, 0]
        ):
            raise ValueError("PI0.5 candidate vision identity differs")
        self.manifest = manifest
        self.snapflow = manifest.get("model_variant") == "snapflow1"
        diagnostic_nfe = os.environ.get("PI05_PORT_NFE")
        if diagnostic_nfe is not None and (
            diagnostic_nfe != "1"
            or not self.thor_optimized
            or precision != "thor_fp8"
            or self.snapflow
        ):
            raise ValueError("PI05_PORT_NFE only supports 1 for the Thor FP8 teacher diagnostic")
        self.diagnostic_nfe = 1 if diagnostic_nfe == "1" else None
        self.sampling_steps = 1 if self.snapflow or self.diagnostic_nfe == 1 else 10
        self.sampling_mode = (
            "snapflow1"
            if self.snapflow
            else "raw_euler_n1_diagnostic"
            if self.diagnostic_nfe == 1
            else "legacy_euler_t10"
        )
        self.noise = None if noise_path is None else np.load(noise_path, allow_pickle=False)
        if self.noise is not None and (
            self.noise.shape != (10, 32)
            or self.noise.dtype != np.float32
            or not np.isfinite(self.noise).all()
        ):
            raise ValueError("PI0.5 candidate noise must be finite FP32 (10,32)")
        self.frontend = Pi05LiberoTransforms(
            candidate / "norm_stats.json", Pi05Tokenizer(candidate / "paligemma_tokenizer.model")
        )
        self._weight_view = tempfile.TemporaryDirectory(prefix="pi05-native-weights-")
        view = Path(self._weight_view.name)
        (view / "model.safetensors").symlink_to(
            (candidate / "weights.safetensors").resolve(strict=True)
        )
        self._closables = []
        try:
            if vision_engine is None:
                self.vision = Pi05TorchscriptVision(
                    vision_artifact, device=device, graph=self.thor_optimized
                )
            else:
                from dexinf.models.pi05.vision_tensorrt import Pi05TensorRTVision

                self.vision = Pi05TensorRTVision(vision_engine, vision_artifact, device=device)
            self.text = NativeTextEmbedding(
                view, native_dir / "libpi05-text-embedding.so", device=device
            )
            self._closables.append(self.text)
            self.conditioning = NativeConditioning(
                view,
                native_dir / "libpi05-conditioning-lt-final.so",
                device=device,
                snapflow=self.snapflow,
            )
            self._closables.append(self.conditioning)
            with safe_open(view / "model.safetensors", framework="pt", device="cpu") as reader:
                base = "paligemma_with_expert.gemma_expert.model.norm.dense"
                names = (
                    base + ".weight",
                    base + ".bias",
                    "action_out_proj.weight",
                    "action_out_proj.bias",
                )
                weights = [reader.get_tensor(name) for name in names]
            shapes = ((3072, 1024), (3072,), (32, 1024), (32,))
            readout_dtype = torch.float32 if self.snapflow else torch.bfloat16
            if any(
                weight.dtype != readout_dtype or tuple(weight.shape) != shape
                for weight, shape in zip(weights, shapes, strict=True)
            ):
                raise ValueError("PI0.5 candidate readout weight geometry differs")
            host = [np.ascontiguousarray(weight.float().numpy()) for weight in weights]
            gpu = int(device.split(":", 1)[1])
            self.final_norm = Stage(
                native_dir / "libpi05-adarms-explicit.so",
                "adarms",
                [F32, F32, ctypes.c_float],
                [U16, F32, F32, U16, U16],
                gpu,
                host[0],
                host[1],
                np.float32(1e-6),
            )
            self._closables.append(self.final_norm)
            self.projection = Stage(
                native_dir / "libpi05-action-projection.so",
                "action_projection",
                [F32, F32],
                [U16, F32],
                gpu,
                host[2],
                host[3],
            )
            self._closables.append(self.projection)
            with thor_fp8_optimization_environment(
                self.thor_fp8_default_profile
            ) as optimization_config:
                self.optimization_config = optimization_config
                self.prefix, self.expert, self.full_graph = self._create_profile(
                    view, native_dir, candidate, prefix_execution=prefix_execution
                )
            ready = self.prefix.has_device_path()
            direct_kv_ready = ready and self.expert.has_device_prefix_update()
            self.prefix_execution = (
                "device_kv"
                if prefix_execution == "device_kv"
                or (prefix_execution == "auto" and direct_kv_ready)
                else "device"
                if prefix_execution == "device" or (prefix_execution == "auto" and ready)
                else "host"
            )
            self.device_prefix_bridge = (
                self.thor_optimized
                and self.prefix_execution != "host"
                and hasattr(self.text.native, "pi05_text_embedding_run_device")
            )
            if quantization is not None:
                from dexinf.models.pi05.building.thor_calibrate import verify_calibration

                self.quantization_scale_source = self.prefix_tokens
                calibration = verify_calibration(
                    quantization,
                    manifest["effective_weight_sha256"],
                    sha256(vision_engine if vision_engine is not None else vision_artifact),
                    prefix_tokens=self.prefix_tokens,
                    scale_source=self.quantization_scale_source,
                )
                self.prefix.quantization_scales(
                    calibration["global_scales"][str(self.quantization_scale_source)]
                )
                self.quantization_sha256 = sha256(quantization)
        except BaseException:
            self.close()
            raise
        libraries = {
            "vision": sha256(vision_artifact),
            "conditioning": self.conditioning.library_sha256,
            "text": self.text.library_sha256,
            "final_adarms": sha256(native_dir / "libpi05-adarms-explicit.so"),
            "action_projection": sha256(native_dir / "libpi05-action-projection.so"),
            **{f"prefix_{key}": value for key, value in self.prefix.library_sha256.items()},
            **{f"expert_{key}": value for key, value in self.expert.library_sha256.items()},
        }
        if vision_engine is not None:
            libraries["vision_engine"] = sha256(vision_engine)
            libraries["vision_engine_report"] = sha256(vision_engine.parent / "build.json")
        sources = source_hashes()
        if any(name == "openpi" or name.startswith("openpi.") for name in sys.modules):
            self.close()
            raise RuntimeError("PI0.5 native candidate imported OpenPI")
        noise_identity = (
            "torch-normal-fp32-per-call"
            if self.noise is None
            else hashlib.sha256(self.noise.tobytes()).hexdigest()
        )
        # Older action-projection libraries capture cuBLAS allocation nodes and
        # cannot be cloned into a child graph. Require the persistent-workspace
        # marker as well as the graph ABI; retain separate graphs for old bundles.
        self.combined_policy_graph = (
            self.thor_optimized
            and precision == "thor_fp8"
            and self.prefix_execution == "device_kv"
            and self.expert_execution == "full_graph"
            and hasattr(self.conditioning.stage.native, "pi05_policy_graph_create")
            and hasattr(self.projection.native, "pi05_action_projection_has_persistent_workspace")
        )
        attention_backend = (
            "tensorcore_m10"
            if all(
                hasattr(layer[3].native, "pi05_expert_attention_run_tensorcore_device")
                for layer in self.expert.layers
            )
            else "cublas"
        )
        residual_fusion = self.expert_execution == "full_graph" and all(
            hasattr(layer[5].native, "pi05_expert_mlp_run_residual_adarms_device")
            for layer in self.expert.layers
        )
        execution = {
            "runtime": f"pi05-native-candidate-{self.vision_backend}-vision",
            "prefix_execution": self.prefix_execution,
            "expert_execution": self.expert_execution,
            "thor_optimized": self.thor_optimized,
            "prefix_tokens": self.prefix_tokens,
            "prefix_buckets": [self.prefix_tokens],
            "native_target": (native_build or {}).get("target", "sm_89"),
            "linear_precision": precision,
            "sampling_mode": self.sampling_mode,
            "optimization_profile": (
                "thor_fp8-default-v1" if self.thor_fp8_default_profile else None
            ),
            "optimization_config": self.optimization_config,
            "vision_backend": self.vision_backend,
            "device_prefix_bridge": self.device_prefix_bridge,
            "quantization_sha256": self.quantization_sha256,
            "combined_policy_graph": self.combined_policy_graph,
            "expert_attention_backend": attention_backend,
            "expert_residual_fusion": residual_fusion,
        }
        if self.prefix522:
            execution.update(
                {
                    "prefix_profile": "two_camera_first_10_text_slots",
                    "physical_image_views": 2,
                    "input_text_slots": 200,
                    "physical_text_slots": 10,
                    "text_selection": "first_10_slots_without_packing",
                    "oversize_behavior": "truncate_first_10_text_slots",
                    "nvfp4_scale_source_prefix_tokens": self.quantization_scale_source,
                }
            )
        if self.diagnostic_nfe is not None:
            execution.update(
                {
                    "diagnostic_nfe": self.diagnostic_nfe,
                    "sampling_steps": self.sampling_steps,
                    "euler_dt": -1.0,
                    "source_time": 1.0,
                    "trained_student": False,
                    "quality_validated": False,
                }
            )
        self.identity = canonical_digest(
            {
                **execution,
                "manifest": sha256(candidate / "manifest.json"),
                "vision_report": sha256(vision_report),
                "libraries": libraries,
                "sources": sources,
                "noise": noise_identity,
            }
        )
        self.capabilities = {
            **execution,
            "schema_version": 1,
            "model_id": "pi05-libero",
            "family": "pi05",
            "variant": "snapflow1-native-candidate" if self.snapflow else "native-candidate",
            "candidate": True,
            "cameras": list(CAMERAS),
            "state_dim": 8,
            "action_dim": 7,
            "chunk_size": 10,
            "batch_size": 1,
            "sampling_steps": self.sampling_steps,
            "nvfp4_activation_scaling": ("calibrated" if quantization is not None else "dynamic")
            if precision == "thor_fp8"
            else None,
            "velocity_clip": 20.0 if self.snapflow else None,
            "noise_mode": "sampled" if self.noise is None else "fixed",
            "fixed_noise_sha256": None if self.noise is None else noise_identity,
            "source_model_sha256": manifest["source_model_sha256"],
            "effective_weight_sha256": manifest["effective_weight_sha256"],
            "vision_sha256": libraries["vision"],
            "library_sha256": libraries,
            "source_sha256": sources,
            "bundle_sha256": self.identity,
            "torch_version": torch.__version__,
            "cuda_runtime_version": torch.version.cuda,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
            "native_build_manifest_sha256": (
                sha256(native_dir / "build-manifest.json") if native_build is not None else None
            ),
            "pytorch_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "openpi_imported": False,
        }

    def _create_profile(
        self, view: Path, native_dir: Path, candidate: Path, *, prefix_execution: str
    ):
        prefix = NativePrefixStack(
            view,
            native_dir,
            device=self.device,
            mixed_weights=self.snapflow,
            graph=self.thor_optimized,
            generated_rope=True,
        )
        self._closables.append(prefix)
        if prefix_execution in ("device", "device_kv") and not prefix.has_device_path():
            raise ValueError("PI0.5 native bundle lacks full device prefix ABI")
        expert = NativeExpertStack(
            None,
            view,
            None,
            None,
            None,
            native_dir,
            device=self.device,
            generated_rope=True,
            generated_layout=True,
            candidate_root=candidate,
        )
        self._closables.append(expert)
        if (
            self.expert_execution in ("device", "graph", "full_graph")
            and not expert.has_device_expert()
        ):
            raise ValueError("PI0.5 native bundle lacks full device expert ABI")
        if prefix_execution == "device_kv" and not expert.has_device_prefix_update():
            raise ValueError("PI0.5 native bundle lacks device KV handoff ABI")
        graph = None
        if self.expert_execution == "full_graph":
            diagnostic_options = (
                {"diagnostic_nfe": self.diagnostic_nfe}
                if getattr(self, "diagnostic_nfe", None) is not None
                else {}
            )
            graph = Pi05FullStepGraph(
                self.conditioning,
                expert,
                self.final_norm,
                self.projection,
                device=self.device,
                thor_optimized=self.thor_optimized,
                **diagnostic_options,
            )
            self._closables.append(graph)
        return prefix, expert, graph

    def close(self) -> None:
        for value in reversed(getattr(self, "_closables", [])):
            value.close()
        self._closables.clear()
        if hasattr(self, "_weight_view"):
            self._weight_view.cleanup()

    def infer(self, request: dict) -> dict:
        with self.lock:
            return self._infer(request)

    def diagnostic_infer(self, request: dict) -> dict:
        """Local-only stage capture for exact ten-step numerical comparison."""
        with self.lock:
            return self._infer(request, capture_steps=True)

    def _infer(self, request: dict, *, capture_steps: bool = False) -> dict:
        torch = self.torch
        if request.get("expected_bundle_sha256") not in (None, self.identity):
            raise ValueError("PI0.5 native candidate identity mismatch")
        observation = upstream_observation(request)
        start = time.perf_counter()
        transformed = self.frontend.input(observation)
        images, image_masks, tokens, token_masks, _ = self.frontend.model_inputs(
            transformed, device=self.device
        )
        prefix522 = self.prefix_tokens == 522
        if self.thor_optimized:
            masked_key = self.frontend.IMAGE_KEYS[2]
            if bool(transformed["image_mask"][masked_key]) or np.any(
                transformed["image"][masked_key]
            ):
                raise ValueError("PI0.5 third camera is not the constant masked image")
        with torch.inference_mode():
            embeddings = self.vision.encode_images(
                images[:2] if prefix522 else images, cache_masked=self.thor_optimized
            )
        camera_keys = self.frontend.IMAGE_KEYS[:2] if prefix522 else self.frontend.IMAGE_KEYS
        text_slots = 10 if prefix522 else 200
        valid_mask = np.concatenate(
            [
                *(np.full(256, transformed["image_mask"][key], np.uint8) for key in camera_keys),
                transformed["tokenized_prompt_mask"][:text_slots].astype(np.uint8),
            ]
        )
        if self.device_prefix_bridge:
            text = self.text.run_device(tokens.to(torch.int32).reshape(200))
            prefix_bits = torch.cat(
                [*embeddings, text.view(torch.bfloat16)[:, :text_slots]], dim=1
            ).view(torch.uint16)
        else:
            prefix_bits = np.ascontiguousarray(
                np.concatenate(
                    [
                        *(bits(embedding) for embedding in embeddings),
                        self.text.run(tokens.detach().cpu().numpy().reshape(200))[:, :text_slots],
                    ],
                    axis=1,
                )
            )
        prefix_run = (
            self.prefix.run_device_kv
            if self.prefix_execution == "device_kv"
            else self.prefix.run_device
            if self.prefix_execution == "device"
            else self.prefix.run
        )
        combined = self.combined_policy_graph
        if combined:
            context = prefix_run(
                prefix_bits, valid_mask, None, None, prepare_only=self.prefix.graph is not None
            )
        else:
            context = prefix_run(prefix_bits, valid_mask, None, None)
        if self.prefix_execution == "device_kv":
            binding_changed = self.expert.update_prefix_device(
                context, valid_mask, prepare_only=combined
            )
            if binding_changed and self.expert_execution == "full_graph":
                self.full_graph._clear_combined()
                self.full_graph.graph = None
        else:
            self.expert.update_prefix(context, valid_mask)
        if self.noise is None:
            x = torch.normal(
                mean=0.0, std=1.0, size=(1, 10, 32), dtype=torch.float32, device=self.device
            )
            noise_used = np.ascontiguousarray(x[0].detach().cpu().numpy())
        else:
            x = torch.from_numpy(self.noise.copy()).to(self.device)[None, ...]
            noise_used = self.noise
        if self.expert_execution == "full_graph":
            if capture_steps:
                raise ValueError("PI0.5 full_graph does not expose per-step diagnostics")
            x = (
                self.full_graph.run(x, prefix=self.prefix, context=context)
                if combined
                else self.full_graph.run(x)
            )
            diagnostic_steps = None
        else:
            dt = torch.tensor(
                -1.0 if getattr(self, "diagnostic_nfe", None) == 1 else -0.1,
                dtype=torch.float32,
                device=self.device,
            )
            step_time = torch.tensor(1.0, dtype=torch.float32, device=self.device)
            diagnostic_steps = [] if capture_steps else None
            for _ in range(self.sampling_steps):
                time_before = np.float32(step_time.item())
                action, condition = self.conditioning.run(
                    np.ascontiguousarray(x.cpu().numpy()), time_before
                )
                hidden = (
                    self.expert.run_device_graph(action, condition)
                    if self.expert_execution == "graph"
                    else self.expert.run_device(action, condition)
                    if self.expert_execution == "device"
                    else self.expert.run(action, condition)
                )
                normalized = np.empty((1, 10, 1024), np.uint16)
                modulation = np.empty(3072, np.float32)
                gate = np.empty((1, 1, 1024), np.uint16)
                self.final_norm.run(hidden, condition, modulation, normalized, gate)
                velocity = np.empty((1, 10, 32), np.float32)
                self.projection.run(normalized, velocity)
                if not np.isfinite(velocity).all():
                    raise ValueError("PI0.5 candidate velocity is nonfinite")
                velocity_tensor = torch.from_numpy(velocity.copy()).to(self.device)
                x = (
                    x - velocity_tensor.clamp(-20.0, 20.0)
                    if self.snapflow
                    else x + dt * velocity_tensor
                )
                if capture_steps:
                    diagnostic_steps.append(
                        {
                            "time": time_before,
                            "suffix": action.copy(),
                            "condition": condition.copy(),
                            "hidden_bf16_bits": hidden.copy(),
                            "normalized_bf16_bits": normalized.copy(),
                            "velocity": velocity.copy(),
                            "state_after": x.detach().cpu().numpy().copy(),
                        }
                    )
                step_time += dt
        actions = np.asarray(self.frontend.output(x[0].detach().cpu().numpy()), dtype=np.float32)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("PI0.5 candidate action geometry differs")
        record_call(request, actions, noise_used, self.identity)
        result = {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "bundle_sha256": self.identity,
            "actions": actions.tolist(),
            "shape": [10, 7],
            "prefix_tokens": self.prefix_tokens,
            "timings": {"policy_wall_ms": (time.perf_counter() - start) * 1000},
            "request_id": request.get("request_id"),
        }
        if capture_steps:
            result["_diagnostic_steps"] = diagnostic_steps
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("candidate", "vision-artifact", "vision-report", "native-dir"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--prefix-execution", choices=("auto", "host", "device", "device_kv"), default="auto"
    )
    parser.add_argument(
        "--expert-execution",
        choices=("auto", "host", "device", "graph", "full_graph"),
        default="auto",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18060)
    args = parser.parse_args()
    if args.bundle is not None:
        if any(
            getattr(args, name.replace("-", "_")) is not None
            for name in ("candidate", "vision-artifact", "vision-report", "native-dir")
        ):
            parser.error("--bundle cannot be combined with individual candidate assets")
        from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle

        verify_candidate_bundle(args.bundle)
        args.candidate = args.bundle / "model"
        args.vision_artifact = args.bundle / "vision/pi05-vision.ts"
        args.vision_report = args.bundle / "vision/report.json"
        args.native_dir = args.bundle / "native"
    elif any(
        getattr(args, name.replace("-", "_")) is None
        for name in ("candidate", "vision-artifact", "vision-report", "native-dir")
    ):
        parser.error("all individual candidate assets are required without --bundle")
    backend = Pi05CandidateNative(
        args.candidate,
        args.vision_artifact,
        args.vision_report,
        args.native_dir,
        device=args.device,
        noise_path=args.noise,
        prefix_execution=args.prefix_execution,
        expert_execution=args.expert_execution,
    )
    try:
        serve(backend, args.host, args.port)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
