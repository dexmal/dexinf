#!/usr/bin/env python3
"""Python SnapFlow reference evaluation only; this is not `dexinf serve`.

One process owns one student. Warp transport batches run serial native-size-1
PyTorch requests; no routing, replicas, retries or deployment promotion occur.
"""

from __future__ import annotations

import argparse
import copy
from email import policy as email_policy
from email.parser import BytesParser
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

sys.dont_write_bytecode = True
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
MAX_BODY_BYTES = 64 * 1024 * 1024


def split_multipart(content_type, body, *, max_batch_size=4):
    """Preserve Warp's text-anchored item order, including optional fields."""
    if (
        not isinstance(content_type, str)
        or "\r" in content_type
        or "\n" in content_type
    ):
        raise ValueError("Invalid Content-Type")
    if not 0 < len(body) <= MAX_BODY_BYTES:
        raise ValueError("Request must contain between 1 byte and 64 MiB")
    message = BytesParser(policy=email_policy.default).parsebytes(
        b"Content-Type: "
        + content_type.encode("ascii")
        + b"\r\nMIME-Version: 1.0\r\n\r\n"
        + body
    )
    if (
        message.get_content_type() != "multipart/form-data"
        or not message.is_multipart()
        or message.defects
    ):
        raise ValueError("Expected valid multipart/form-data")
    parts = []
    for part in message.iter_parts():
        if (
            part.is_multipart()
            or part.defects
            or part.get_content_disposition() != "form-data"
        ):
            raise ValueError("Malformed multipart item")
        name = part.get_param("name", header="content-disposition")
        if not isinstance(name, str):
            raise ValueError("Multipart field is missing its name")
        parts.append((name, part.get_filename(), part.get_payload(decode=True)))
    sizes = [
        value
        for name, filename, value in parts
        if name == "batch_size" and filename is None
    ]
    if (
        any(
            name == "batch_size" and filename is not None for name, filename, _ in parts
        )
        or len(sizes) > 1
    ):
        raise ValueError("Expected one optional scalar batch_size")
    batched = bool(sizes)
    if batched:
        try:
            size = int(sizes[0])
        except ValueError as error:
            raise ValueError("batch_size must be an integer") from error
        if not 1 <= size <= max_batch_size:
            raise ValueError(f"batch_size must be in 1..{max_batch_size}")
        groups = []
        for part in parts:
            if part[0] == "batch_size":
                continue
            if part[0] == "text" and part[1] is None:
                groups.append([])
            if not groups:
                raise ValueError("Each Warp batch item must begin with text")
            groups[-1].append(part)
        if len(groups) != size:
            raise ValueError("batch_size does not match text-anchored items")
    else:
        groups = [parts]
    requests = []
    for group in groups:
        fields, images = {}, []
        for name, filename, value in group:
            if filename is not None:
                if name != "image":
                    raise ValueError("Only three current-view image files are accepted")
                images.append(BytesIO(value))
            else:
                if (
                    name
                    not in {
                        "text",
                        "states",
                        "robot_type",
                        "speed",
                        "control_mode",
                        "temperature",
                    }
                    or name in fields
                ):
                    raise ValueError("Unknown or duplicate multipart field")
                fields[name] = value.decode("utf-8")
        # The public RoboTwin client sends this legacy field. It does not
        # control the DM05 flow sampler; support only its fixed public value.
        if "temperature" in fields:
            try:
                temperature = float(fields["temperature"])
            except ValueError as error:
                raise ValueError(
                    "Legacy temperature must be finite and exactly 1.0"
                ) from error
            if not math.isfinite(temperature) or temperature != 1.0:
                raise ValueError("Legacy temperature must be finite and exactly 1.0")
        if (
            "states" not in fields
            or (batched and "text" not in fields)
            or len(images) != 3
        ):
            raise ValueError("Each item requires states and exactly three image files")
        requests.append(
            {
                "text": fields.get("text", ""),
                "states": fields["states"],
                "images": images,
                "robot_type": fields.get("robot_type") or None,
                "speed": fields.get("speed") or None,
                "control_mode": fields.get("control_mode") or None,
            }
        )
    return batched, requests


class ReferencePolicy:
    """Actual DM05 one-step student plus the public RoboTwin transforms."""

    diffusion_steps = 1
    entry_path = Path(__file__)

    def validate_model(self, adapter):
        if self.manifest.get("variant") != "snapflow1":
            raise ValueError("Reference evaluator requires a RoboTwin2 SnapFlow student")
        adapter.assert_target_time(trained=True)

    def __init__(self, adapter, package, *, processor=None, seed=None):
        import numpy as np
        import torch
        from transformers import AutoProcessor
        import opendm.data.normalize as normalize
        from opendm.constants.robot import ROBOT_STATE_DESCS, RobotType
        from opendm.data.augmentations import NoAugmentationPipeline
        from opendm.data.transforms import (
            ChatTokenization,
            Denormalize,
            Normalize,
            Pipeline,
            PixelTransform,
            ToDevice,
        )
        from opendm.exp.dm05_exp import DM05InferenceConfig
        from dexinf.artifacts import read_json
        from dexinf.models import resolve_model

        self.package = resolve_model(package)
        manifest_path = self.package.path / "manifest.json"
        self.manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        definition = self.package.definition
        if (
            definition["model_id"] != "dm05-robotwin2"
            or definition["chunk_size"] != 50
            or definition["action_dim"] != 14
            or definition["state_dim"] != 14
            or not definition["add_state"]
        ):
            raise ValueError(
                "Reference evaluator requires a RoboTwin2 SnapFlow student (3 views, state14, chunk50/action14)"
            )
        if (
            adapter.definition["model_id"] != definition["model_id"]
            or adapter.definition["chunk_size"] != 50
        ):
            raise ValueError(
                "Loaded adapter disagrees with the student model definition"
            )
        self.validate_model(adapter)
        self.adapter = adapter.eval()
        parameter = adapter.model.model.action_in_proj.weight
        self.device, self.dtype = parameter.device, parameter.dtype
        self.image_dtype = self.dtype
        self.lock = threading.RLock()
        self.generator = torch.Generator(device=self.device)
        if seed is not None:
            self._seed(seed)
            self.stream_seed = seed
        else:
            self.stream_seed = self.generator.seed()
        self.config = DM05InferenceConfig(
            backend="default",
            diffusion_steps=self.diffusion_steps,
            output_action_dim=14,
            image_prompts=list(definition["image_prompts"]),
            clip_to_bounds=True,
        )
        config = self.config
        config.device = self.device
        config.model = adapter.model
        config.is_history = False
        # Public RoboTwin actions are already absolute. ActionAbsolute must not
        # add the observed joint state a second time.
        config.use_absolute_action = False
        config.default_robot_type = RobotType.ALOHA_ROBOTWIN2.value
        config.default_state_desc = list(ROBOT_STATE_DESCS[RobotType.ALOHA_ROBOTWIN2])
        config.default_speed = "0.5"
        config.default_control_mode = None
        self.processor = processor or AutoProcessor.from_pretrained(
            str(self.package.path), local_files_only=True, trust_remote_code=True
        )
        norm_path = self.package.path / "norm_stats.json"
        config.norm_stats_file = normalize.load_norm_stats_file(str(norm_path))
        selected = config.norm_stats_file.select(config.default_robot_type)
        for field in ("state", "action"):
            if config._norm_vector_dim(selected[field], field) != 14:
                raise ValueError(
                    f"Student normalization {field} must have 14 dimensions"
                )
            for name in ("q01", "q99"):
                if (
                    getattr(selected[field], name) is None
                    or not np.isfinite(getattr(selected[field], name)).all()
                ):
                    raise ValueError(
                        f"Student normalization requires finite {field}.{name}"
                    )
        # These are exactly the default official RoboTwin preprocessing steps.
        # Construct them on the requested device without _initialize's global
        # CUDA-availability override or loading a second model.
        self.input_transform = Pipeline(
            [
                PixelTransform(transform_pipeline=NoAugmentationPipeline()),
                Normalize(
                    norm_stats_path=str(norm_path),
                    norm_keys=["state"],
                    use_quantiles=True,
                    norm_stats_file=config.norm_stats_file,
                    clip_to_bounds=True,
                ),
                ChatTokenization(
                    processor=self.processor,
                    n_bins=256,
                    max_length=1024,
                    image_prompts=config.image_prompts,
                    add_state=True,
                    is_history=False,
                    max_history_images=5,
                    enable_logging=False,
                ),
                ToDevice(device=self.device),
            ]
        )
        self.output_transform = Pipeline(
            [
                Denormalize(
                    norm_stats_path=str(norm_path),
                    norm_keys=["action"],
                    use_quantiles=True,
                    norm_stats_file=config.norm_stats_file,
                ),
            ]
        )

    @classmethod
    def load(cls, package, *, device="cuda", seed=None):
        from dexinf.models.dm05.snapflow import DM05DistillationAdapter

        adapter = DM05DistillationAdapter.load_student(package, device=device)
        return cls(adapter, package, seed=seed)

    def _seed(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        self.generator.manual_seed(seed)

    def describe(self):
        import opendm.exp.dm05_exp as exp
        import opendm.data.transforms as transforms
        from dexinf.artifacts import hash_file

        return {
            "ready": True,
            "backend": "python_snapflow_reference_evaluation_only",
            "model_id": self.package.definition["model_id"],
            "variant": "snapflow1",
            "model_sha256": self.package.identity["model_sha256"],
            "weights_sha256": self.package.identity["files"]["model.safetensors"][
                "sha256"
            ],
            "source_model_sha256": self.manifest["source"]["model_sha256"],
            "source_weights_sha256": self.manifest["source"]["files"][
                "model.safetensors"
            ]["sha256"],
            "cameras": self.package.definition["cameras"],
            "state_dim": 14,
            "chunk_size": 50,
            "action_dim": 14,
            "action_mode": "absolute",
            "precision_policy": self.adapter.recipe.precision_policy,
            "diffusion_steps": 1,
            "current_time": 1,
            "target_time": 0,
            "model_batch_size": 1,
            "max_transport_batch_size": 4,
            "noise_protocol": "serialized model-local torch.Generator stream; optional request-local seed",
            "stream_seed": self.stream_seed,
            "public_rgb_encoding_required": True,
            "opendm_exp_sha256": hash_file(exp.__file__),
            "opendm_transforms_sha256": hash_file(transforms.__file__),
            "reference_entry_sha256": hash_file(self.entry_path),
            "quality_status": "not_evaluated",
        }

    def prepare(self, **kwargs):
        import numpy as np

        data = self.config._prepare_model_input(**kwargs)
        if data["state"].shape != (14,) or not np.isfinite(data["state"]).all():
            raise ValueError("RoboTwin state must contain exactly 14 finite values")
        if data["meta_data"]["robot_type"] != self.config.default_robot_type:
            raise ValueError("This reference model only accepts Aloha RoboTwin2")
        return data

    def predict(self, data, *, seed=None, initial_noise=None):
        import numpy as np
        import torch

        with self.lock, torch.inference_mode():
            original_state = data["state"].copy()
            model_input = self.input_transform(copy.deepcopy(data))
            tensor_inputs = {
                key: model_input[key]
                for key in (
                    "input_ids",
                    "attention_mask",
                    "token_type_ids",
                    "pixel_values",
                )
            }
            if tensor_inputs["input_ids"].shape[0] != 1:
                raise ValueError("Reference model execution is fixed at batch size 1")
            if tensor_inputs["input_ids"].shape[1] > 1024:
                raise ValueError("RoboTwin prefix exceeds the public 1024-token limit")
            tensor_inputs["pixel_values"] = tensor_inputs["pixel_values"].to(
                self.device, self.image_dtype
            )
            mask = torch.zeros((1, 1, 32), device=self.device, dtype=torch.bool)
            mask[..., :14] = True
            if seed is not None:
                if type(seed) is not int or not 0 <= seed < 2**63:
                    raise ValueError("seed must be an integer in [0,2**63)")
                generator = torch.Generator(device=self.device).manual_seed(seed)
            else:
                generator = self.generator
            if initial_noise is None:
                initial_noise = torch.randn(
                    (1, 50, 32),
                    generator=generator,
                    device=self.device,
                    dtype=self.dtype,
                )
            else:
                initial_noise = initial_noise.to(device=self.device, dtype=self.dtype)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            normalized = self.adapter.inference_action(
                initial_noise=initial_noise, action_mask=mask, **tensor_inputs
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if (
                tuple(normalized.shape) != (1, 50, 32)
                or not torch.isfinite(normalized).all()
            ):
                raise RuntimeError(
                    "Student must return finite normalized [1,50,32] actions"
                )
            raw = normalized.float().cpu().numpy()[0, :, :14]
            output = self.output_transform(
                {"action": raw, "state": original_state, "meta_data": data["meta_data"]}
            )["action"]
            if output.shape != (50, 14) or not np.isfinite(output).all():
                raise RuntimeError(
                    "Public output must be finite absolute [50,14] actions"
                )
            return output, elapsed_ms


def create_app(policy):
    from flask import Flask, jsonify, request
    from werkzeug.exceptions import BadRequest

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES

    @app.get("/health")
    @app.get("/healthz")
    def health():
        return jsonify(policy.describe())

    @app.post("/process_frame")
    def process_frame():
        try:
            with policy.lock:
                batched, items = split_multipart(
                    request.content_type, request.get_data()
                )
                # Decode/validate all items before drawing noise or invoking a model.
                inputs = [policy.prepare(**item) for item in items]
                outputs, timings = [], []
                for item in inputs:
                    actions, elapsed = policy.predict(item)
                    outputs.append(actions.tolist())
                    timings.append(elapsed)
                return jsonify(
                    {
                        "response": outputs if batched else outputs[0],
                        "model_latency_ms": timings if batched else timings[0],
                        "model_batch_size": 1,
                        "transport_batch_size": len(outputs),
                        "reference_only": True,
                    }
                )
        except (ValueError, TypeError, BadRequest) as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/v1/infer")
    def infer():
        try:
            with policy.lock:
                body = request.get_json(force=True)
                if not isinstance(body, dict):
                    raise ValueError("request body must be an object")
                sampling = body.get("sampling", {})
                if (
                    not isinstance(sampling, dict)
                    or set(sampling) - {"num_steps", "seed"}
                    or type(sampling.get("num_steps", policy.diffusion_steps)) is not int
                    or sampling.get("num_steps", policy.diffusion_steps) != policy.diffusion_steps
                ):
                    raise ValueError(f"This model requires fixed sampling.num_steps={policy.diffusion_steps}")
                parsed = policy.config._prepare_input(body)
                data = policy.prepare(
                    text=parsed["prompt"],
                    images=parsed["images"],
                    states=parsed["state"].tolist(),
                    robot_type=parsed["meta_data"]["robot_type"],
                    speed=parsed["meta_data"]["speed"],
                    control_mode=parsed["meta_data"]["control_mode"],
                )
                start = time.perf_counter()
                actions, elapsed = policy.predict(data, seed=sampling.get("seed"))
                return jsonify(
                    {
                        "actions": actions.tolist(),
                        "metadata": {
                            "latency_ms": (time.perf_counter() - start) * 1000,
                            "model_latency_ms": elapsed,
                            "reference_only": True,
                            "model_sha256": policy.package.identity["model_sha256"],
                        },
                    }
                )
        except (ValueError, TypeError, BadRequest) as error:
            return jsonify({"error": str(error)}), 400

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["inference"], default="inference")
    parser.add_argument("--model_name_or_path", "--model", dest="model", required=True)
    parser.add_argument(
        "--opendm-source", default=os.environ.get("DEXINF_OPENDM_SOURCE")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7891)
    parser.add_argument(
        "--seed", type=int, help="Model-local stream seed; never resets per request"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    if os.environ.get("DM05_INFERENCE_SEED") is not None:
        parser.error(
            "Unset DM05_INFERENCE_SEED; this reference uses an explicit model-local noise stream"
        )
    from dexinf.integrations.opendm.source import resolve_source
    from dexinf.artifacts import utc8_now

    root = resolve_source(args.opendm_source)
    if root is None:
        parser.error(
            "--opendm-source or DEXINF_OPENDM_SOURCE must identify the pinned OpenDM checkout"
        )
    sys.path.insert(0, str(root))
    reference = ReferencePolicy.load(args.model, device=args.device, seed=args.seed)
    print(
        json.dumps({"at_utc8": utc8_now(), **reference.describe()}, ensure_ascii=False),
        flush=True,
    )
    create_app(reference).run(
        host=args.host, port=args.port, debug=False, threaded=False, use_reloader=False
    )


if __name__ == "__main__":
    main()
