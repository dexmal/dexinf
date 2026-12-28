#!/usr/bin/env python3
"""Original RoboTwin2 teacher confirmation via pinned OpenDM fast inference.

One process owns one base model. No distillation/target-time parameters are
attached. Shared transport/transforms preserve the student's public RGB contract.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.scripts.eval.serve_snapflow_reference import ReferencePolicy, create_app  # noqa: E402


class TeacherAdapter:
    """Call the existing fast runtime with explicitly supplied diffusion noise."""

    def __init__(self, model, definition, runtime):
        self.model, self.definition, self.runtime = model, definition, runtime

    def eval(self):
        self.model.eval()
        return self

    def inference_action(self, *, initial_noise, action_mask, **inputs):
        expected = (1, self.definition["chunk_size"], 32)
        if tuple(initial_noise.shape) != expected:
            raise ValueError(f"initial_noise must have shape {expected}")
        # Preserve OpenDM's own 10-step Euler implementation and precision
        # context. Never reimplement it with SnapFlow clipping or target times.
        with self.runtime._precision_context():
            return self.runtime.infer(
                images=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                token_type_ids=inputs["token_type_ids"],
                diffusion_input_noise=initial_noise,
                action_mask=action_mask,
                diffusion_steps=10,
            )


class TeacherPolicy(ReferencePolicy):
    diffusion_steps = 10
    entry_path = Path(__file__)

    def validate_model(self, adapter):
        if (
            self.manifest.get("variant", "base") != "base"
            or self.package.definition["sampling"] != {"method": "legacy_euler", "steps": 10}
            or hasattr(adapter.model.model, "target_time_mlp")
        ):
            raise ValueError("Teacher confirmation requires the original 10-step base model")

    @classmethod
    def load(cls, package, *, device="cuda", seed=None, vision_engine=None):
        import torch
        from dexinf.models import resolve_model
        from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
        from opendm.infer.dm05_infer import DM05FastInferRuntime
        from opendm.infer.dm05_trt_utils import ensure_dm05_fast_inference_engine

        source = resolve_model(package)
        if source.model_id != "dm05-robotwin2" or source.definition["sampling"] != {
            "method": "legacy_euler",
            "steps": 10,
        }:
            raise ValueError("Teacher confirmation requires the original RoboTwin2 base model")
        if torch.device(device).type != "cuda":
            raise ValueError("The OpenDM fast teacher reference requires CUDA")
        config = DM05Config.from_pretrained(str(source.path), local_files_only=True)
        config.chunk_size = 50
        if getattr(config, "sampling_mode", "legacy_euler") not in (
            None,
            "legacy_euler",
        ) or getattr(config, "snapflow_target_time_embedding", False):
            raise ValueError("Teacher config contains student sampling settings")
        model, loading = DM05ForConditionalGeneration.from_pretrained(
            str(source.path),
            config=config,
            dtype=torch.bfloat16,
            local_files_only=True,
            output_loading_info=True,
        )
        if any(
            loading.get(key)
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError(f"Teacher checkpoint did not load strictly: {loading}")
        model.set_precision_policy("bf16_mixed")
        model.set_attention_implementation(
            llm_attn_implementation="flex_attention",
            vision_attn_implementation="sdpa",
            action_attn_implementation="sdpa",
            bf16=True,
        )
        # Match DM05ModelConfig's default CUDA runtime options. Its Liger
        # normalization remains part of fast prefix execution.
        model._apply_liger_kernel()
        prefix_norm = model.model.vlm.model.language_model.layers[0].input_layernorm
        if not prefix_norm.forward.__module__.startswith("liger_kernel"):
            raise ValueError("Teacher baseline requires actual Liger prefix normalization")
        model.eval()
        # Warp may start independent processes from the same read-only source
        # snapshot. Never let their implicit builders race on OpenDM's shared
        # checkpoints/trt_engines/dm05_vision.engine default.
        engine_workspace = None
        if vision_engine is None:
            engine_workspace = tempfile.TemporaryDirectory(prefix="dexinf-teacher-vision-")
            vision_engine = str(Path(engine_workspace.name) / "vision.engine")
        engine = ensure_dm05_fast_inference_engine(
            checkpoint=str(source.path),
            engine_path=vision_engine,
            num_images=3,
            force_rebuild=False,
        )
        model.to(device)
        runtime = DM05FastInferRuntime(
            model,
            vision_trt_engine_path=engine,
            num_current_images=3,
            diffusion_steps=10,
            is_history=False,
            prefix_len=1024,
        )
        result = cls(TeacherAdapter(model, source.definition, runtime), source.path, seed=seed)
        result._engine_workspace = engine_workspace
        if result.dtype != runtime.noise_dtype:
            raise ValueError("Teacher noise dtype differs from the pinned fast runtime")
        # Cast original FP32 preprocessed pixels straight to TRT's input type,
        # preserving the baseline fast frontend's conversion order.
        result.image_dtype = runtime.vision_trt_runner.input_dtype
        return result

    def describe(self):
        import opendm.exp.dm05_exp as exp
        import opendm.data.transforms as transforms
        import opendm.infer.dm05_infer as infer
        from dexinf.artifacts import hash_file

        identity = self.package.identity
        return {
            "ready": True,
            "backend": "python_opendm_fast_teacher_evaluation_only",
            "model_id": self.package.model_id,
            "variant": "base",
            "model_sha256": identity["model_sha256"],
            "weights_sha256": identity["files"]["model.safetensors"]["sha256"],
            "source_model_sha256": identity["model_sha256"],
            "source_weights_sha256": identity["files"]["model.safetensors"]["sha256"],
            "cameras": self.package.definition["cameras"],
            "state_dim": 14,
            "chunk_size": 50,
            "action_dim": 14,
            "action_mode": "absolute",
            "precision_policy": "bf16_mixed",
            "liger_kernel": True,
            "prefix_attention": "flex_attention",
            "prefix_norm_implementation": self.adapter.model.model.vlm.model.language_model.layers[
                0
            ].input_layernorm.forward.__module__,
            "diffusion_steps": 10,
            "sampling_method": "legacy_euler",
            "target_time_embedding": False,
            "model_batch_size": 1,
            "max_transport_batch_size": 4,
            "noise_protocol": "serialized model-local torch.Generator stream; optional request-local seed",
            "stream_seed": self.stream_seed,
            "public_rgb_encoding_required": True,
            "opendm_exp_sha256": hash_file(exp.__file__),
            "opendm_transforms_sha256": hash_file(transforms.__file__),
            "opendm_fast_runtime_sha256": hash_file(infer.__file__),
            "vision_engine_sha256": hash_file(self.adapter.runtime.vision_trt_engine_path),
            "reference_entry_sha256": hash_file(self.entry_path),
            "shared_transport_sha256": hash_file(ReferencePolicy.entry_path),
            "quality_status": "not_evaluated",
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["inference"], default="inference")
    parser.add_argument("--model_name_or_path", "--model", dest="model", required=True)
    parser.add_argument("--opendm-source", default=os.environ.get("DEXINF_OPENDM_SOURCE"))
    parser.add_argument("--vision-engine", default=os.environ.get("DEXINF_TEACHER_VISION_ENGINE"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7891)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    if os.environ.get("DM05_INFERENCE_SEED") is not None:
        parser.error("Unset DM05_INFERENCE_SEED; this reference uses a model-local noise stream")
    from dexinf.integrations.opendm.source import resolve_source
    from dexinf.artifacts import utc8_now

    root = resolve_source(args.opendm_source)
    if root is None:
        parser.error("A pinned OpenDM source checkout is required")
    sys.path.insert(0, str(root))
    reference = TeacherPolicy.load(
        args.model, device=args.device, seed=args.seed, vision_engine=args.vision_engine
    )
    print(
        json.dumps({"at_utc8": utc8_now(), **reference.describe()}, ensure_ascii=False), flush=True
    )
    create_app(reference).run(
        host=args.host, port=args.port, debug=False, threaded=False, use_reloader=False
    )


if __name__ == "__main__":
    main()
