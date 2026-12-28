#!/usr/bin/env python3
"""Export a real RoboTwin SnapFlow student oracle with native-matched vision.

This is an offline diagnostic, not a latency benchmark or a parity PASS writer.
ReferencePolicy owns preprocessing/postprocessing and DM05DistillationAdapter
owns the target-time-aware one-step sampler. Vision uses the original OpenDM
FP16 TensorRT runner; prefix MLPs use the student's BF16 weights.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
from io import BytesIO
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dexinf.artifacts import (  # noqa: E402
    contained_file,
    file_record,
    hash_file,
    load_bundle,
    read_json,
    utc8_now,
    write_json,
)
from dexinf.integrations.opendm.source import OPENDM_REVISION, resolve_source  # noqa: E402
from tools.scripts.export_opendm_reference import export_tensor, select_requests  # noqa: E402


CAMERAS = ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]


def native_request(request, image_names, request_id, bundle_sha256=None):
    """Reject metadata that the native wire could not faithfully carry."""
    import math

    if (
        request.get("robot_type") not in (None, "", "Aloha RoboTwin2")
        or str(request.get("speed") or "0.5") != "0.5"
        or request.get("control_mode") not in (None, "")
    ):
        raise ValueError("Native comparison cannot discard nondefault prompt metadata")
    state = request.get("states")
    if (
        not isinstance(request.get("text"), str)
        or not request["text"].strip()
        or not isinstance(state, list)
        or len(state) != 14
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in state)
        or len(image_names) != 3
    ):
        raise ValueError("Expected an instruction, 14 finite state values and three images")
    result = {
        "schema_version": 1,
        "request_id": request_id,
        "instruction": request["text"],
        "state": state,
        "images": {camera: {"path": name} for camera, name in zip(CAMERAS, image_names)},
    }
    if bundle_sha256 is not None:
        result["expected_bundle_sha256"] = bundle_sha256
    return result


def fixed_noise(path=None, *, seed=20260915):
    """The exported CPU BF16 bytes, not a CUDA RNG seed, define shared noise."""
    import numpy as np
    import torch

    if path is None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        result = torch.randn(
            (1, 50, 32),
            dtype=torch.bfloat16,
            device="cpu",
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )
    else:
        payload = Path(path).read_bytes()
        if len(payload) != 50 * 32 * 2:
            raise ValueError("Noise must contain exactly 1600 little-endian BF16 values")
        bits = np.frombuffer(payload, dtype="<u2").astype(np.uint16, copy=True)
        result = torch.from_numpy(bits).view(torch.bfloat16).reshape(1, 50, 32)
    if not torch.isfinite(result).all():
        raise ValueError("Noise must contain only finite BF16 values")
    return result


def validate_vision(
    runner,
    expected_record,
    *,
    image_count=3,
    image_size=448,
    image_tokens=256,
    hidden_size=2560,
):
    import torch

    if runner.engine_identity != {
        "sha256": expected_record["sha256"],
        "bytes": expected_record["size_bytes"],
    }:
        raise ValueError("Loaded vision engine bytes differ from the selected artifact")
    if runner.input_dtype != torch.float16 or runner.output_dtype != torch.float16:
        raise ValueError("Native-matched vision requires FP16 input and output")
    if tuple(runner.input_shape) != (image_count, 3, image_size, image_size) or tuple(
        runner.output_shape
    ) != (image_count, image_tokens, hidden_size):
        raise ValueError("Vision engine shape differs from the public model contract")


@contextmanager
def capture_reference(policy, runner):
    """Scope vision substitution and observation to one real Policy.predict.

    Capture the processor's original pixels before ReferencePolicy casts inputs
    to the action dtype. Passing FP16 pixels here prevents an extra BF16->FP16
    conversion that the native preprocessor does not perform. The original
    adapter still builds prefix KV and executes its real SnapFlowMethod.sample.
    """
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    captured = {"adapter_calls": 0, "vision_calls": 0}
    transform = policy.input_transform
    inference = policy.adapter.inference_action
    vlm = policy.adapter.model.model.vlm.model

    def observe_transform(data):
        result = transform(data)
        captured["inputs"] = {
            key: result[key].detach().clone()
            for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values")
        }
        # Normalize updates the input mapping in place; ChatTokenization returns
        # a new tensor mapping without state. Preserve the normalized prompt state.
        captured["normalized_state"] = copy.deepcopy(data["state"])
        return result

    def vision(pixel_values, **kwargs):
        if kwargs != {"return_dict": True}:
            raise ValueError(
                "Unexpected Gemma3 vision contract; only pooled features are supported"
            )
        captured["vision_calls"] += 1
        if captured["vision_calls"] != 1:
            raise ValueError("Expected exactly one current-view vision call without history")
        if pixel_values.dtype != torch.float16:
            raise ValueError("Vision input lost the original FP16 pixel precision")
        features = runner(pixel_values)
        captured["vision_input"] = pixel_values.detach().clone()
        captured["vision_features"] = features.detach().clone()
        return BaseModelOutputWithPooling(pooler_output=features)

    def observe_inference(*, initial_noise, action_mask, **inputs):
        captured["adapter_calls"] += 1
        if captured["adapter_calls"] != 1 or "inputs" not in captured:
            raise ValueError("Expected exactly one adapter call after official preprocessing")
        captured["noise"] = initial_noise.detach().clone()
        captured["action_mask"] = action_mask.detach().clone()
        inputs["pixel_values"] = (
            captured["inputs"]["pixel_values"]
            .to(device=policy.device, dtype=torch.float16)
            .contiguous()
        )
        normalized = inference(initial_noise=initial_noise, action_mask=action_mask, **inputs)
        captured["normalized_actions"] = normalized.detach().clone()
        return normalized

    with (
        patch.object(policy, "input_transform", observe_transform),
        patch.object(policy.adapter, "inference_action", observe_inference),
        patch.object(vlm, "get_image_features", vision),
    ):
        yield captured
    if captured["adapter_calls"] != 1 or captured["vision_calls"] != 1:
        raise ValueError("Student inference did not execute the selected vision and actual adapter")


def export_normalized(directory, normalized):
    """Preserve actual sampler precision; BF16 rounding is auxiliary only."""
    import torch

    if (
        normalized.dtype not in (torch.float32, torch.bfloat16)
        or tuple(normalized.shape) != (1, 50, 32)
        or not torch.isfinite(normalized).all()
        or torch.count_nonzero(normalized[..., 14:])
    ):
        raise ValueError("Expected finite normalized [1,50,32] with zero masked dimensions")
    original = export_tensor(directory / "normalized_actions.npy", normalized[0])
    rounded = export_tensor(
        directory / "rounded_reference_actions.bf16", normalized[0].to(torch.bfloat16)
    )
    rounded["derivation"] = "auxiliary_cast_of_actual_reference_to_bf16_not_primary_parity"
    return {
        "normalized_actions.npy": original,
        "rounded_reference_actions.bf16": rounded,
    }


def export_golden(directory, captured, request, image_names, source):
    """Write raw tensors understood by the existing CPU Rust verify-golden CLI."""
    import numpy as np

    tensors = {}
    arrays = {
        key: captured["inputs"][key].detach().cpu().numpy()
        for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values")
    }
    arrays["normalized_state"] = np.asarray(captured["normalized_state"])
    for key, array in arrays.items():
        dtype = "<i8" if key in ("input_ids", "attention_mask", "token_type_ids") else "<f4"
        array = np.asarray(array, dtype=dtype)
        filename = f"golden-{key}.bin"
        array.tofile(directory / filename)
        tensors[key] = {
            "file": filename,
            "dtype": dtype,
            "shape": list(array.shape),
            "sha256": hash_file(directory / filename),
        }
    write_json(
        directory / "manifest.json",
        {
            "version": 1,
            "oracle": {
                key + "_sha256": source.identity["files"][name]["sha256"]
                for key, name in (
                    ("tokenizer", "tokenizer.json"),
                    ("norm_stats", "norm_stats.json"),
                )
            },
            "request": {
                "prompt": request["text"],
                "state": request["states"],
                "robot_type": "Aloha RoboTwin2",
                "speed": "0.5",
                "control_mode": None,
                "image_keys": source.definition["cameras"],
                "image_files": image_names,
                "add_state": True,
                "max_length": 1024,
            },
            "tensors": tensors,
        },
    )


def select_vision(args, source):
    """Optionally bind the reference to all bytes of an actual candidate bundle."""
    bundle_sha = None
    if args.bundle is not None:
        bundle_path = args.bundle.resolve(strict=True)
        bundle = load_bundle(bundle_path, require_parity=False)
        if (
            any(
                bundle["source"].get(key) != source.identity.get(key)
                for key in ("model_sha256", "files", "revision")
            )
            or bundle["model_id"] != "dm05-robotwin2"
            or bundle["variant"] != "snapflow1"
            or bundle["plan"] != "bf16_mixed"
        ):
            raise ValueError("Bundle must contain this exact RoboTwin student with BF16 prefix")
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        config = tomllib.loads(
            contained_file(bundle_path, bundle["runtime"]["dm05"]["config"]).read_text()
        )
        if (
            any(key.startswith("prefix_mlp_") for key in config)
            or config.get("sampling_mode") != "snapflow1"
            or config.get("diffusion_steps") != 1
        ):
            raise ValueError("Bundle runtime must execute the selected prefix and SnapFlow1")
        relative = config.get("vision_engine")
        if relative not in bundle["files"]:
            raise ValueError("Bundle vision engine must be inventoried")
        engine = contained_file(bundle_path, relative)
        if args.vision_engine is not None and file_record(args.vision_engine) != file_record(
            engine
        ):
            raise ValueError("Explicit vision engine differs from the candidate bundle")
        bundle_sha = hash_file(bundle_path / "manifest.json")
    elif args.vision_engine is not None:
        engine = args.vision_engine.resolve(strict=True)
    else:
        raise ValueError("Supply --bundle or an existing --vision-engine")
    return engine, bundle_sha


def run(args):
    import numpy as np
    import torch
    import tensorrt

    upstream = resolve_source(args.opendm_source)
    if upstream is None:
        raise ValueError("--opendm-source must identify the pinned clean OpenDM checkout")
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if (name == "opendm" or name.startswith("opendm.")) and origin:
            if not Path(origin).resolve().is_relative_to(upstream):
                raise ValueError("OpenDM from a different checkout is already loaded")
    sys.path.insert(0, str(upstream))
    from opendm.infer.dm05_trt_utils import DM05VisionTensorRTRunner
    from tools.scripts.eval.serve_snapflow_reference import ReferencePolicy
    from dexinf.models.dm05.snapflow import TARGET_KEYS

    output = args.output.expanduser().absolute()
    if output.exists():
        raise ValueError(f"Refusing to overwrite reference output: {output}")
    if args.request is not None:
        path = args.request.resolve(strict=True)
        selected = [(path, read_json(path))]
    else:
        selected = select_requests(args.requests.resolve(), split=args.split, limit=args.limit)
    policy = ReferencePolicy.load(args.model, device=args.device, seed=args.seed)
    if policy.dtype != torch.bfloat16 or policy.adapter.recipe.precision_policy != "bf16_mixed":
        raise ValueError("Native-matched student requires actual BF16 mixed weights")
    engine_path, bundle_sha = select_vision(args, policy.package)
    engine_record = file_record(engine_path)
    runner = DM05VisionTensorRTRunner(engine_path, device=policy.device)
    validate_vision(runner, engine_record)
    noise = fixed_noise(args.noise_bf16, seed=args.seed)
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "running", "created_at_utc8": utc8_now()})
    noise_record = export_tensor(output / "noise.bf16", noise)
    target_time = {}
    for name, tensor in policy.adapter.model.state_dict().items():
        if name in TARGET_KEYS:
            filename = name + ".bf16"
            target_time[name] = {
                "file": filename,
                **export_tensor(output / filename, tensor),
            }
    cases = []
    for index, (path, request) in enumerate(selected):
        directory = output / f"case-{index:03d}"
        directory.mkdir()
        relative_images = request.get("images")
        if not isinstance(relative_images, list) or len(relative_images) != 3:
            raise ValueError("Request must contain exactly three current-view images")
        images, image_names, image_records = [], [], []
        for number, relative in enumerate(relative_images):
            original = contained_file(path.parent, relative)
            payload = original.read_bytes()
            if not (payload.startswith(b"\x89PNG\r\n\x1a\n") or payload.startswith(b"\xff\xd8")):
                raise ValueError("Native comparison requires PNG or JPEG image bytes")
            name = f"image-{number}{original.suffix.lower()}"
            shutil.copyfile(original, directory / name)
            images.append(BytesIO(payload))
            image_names.append(name)
            image_records.append({"file": name, **file_record(directory / name)})
        wire = native_request(request, image_names, directory.name, bundle_sha)
        write_json(directory / "native-request.json", wire)
        shutil.copyfile(path, directory / "source-request.json")
        prepared = policy.prepare(
            text=request["text"],
            states=request["states"],
            images=images,
            robot_type=request.get("robot_type"),
            speed=request.get("speed"),
            control_mode=request.get("control_mode"),
        )
        boundaries_context = nullcontext()
        if getattr(args, "layer_boundaries", False):
            from tools.scripts.snapflow_boundaries import capture_layer_boundaries

            boundaries_context = capture_layer_boundaries(policy.adapter)
        with (
            capture_reference(policy, runner) as captured,
            boundaries_context as boundaries,
        ):
            actions, diagnostic_ms = policy.predict(prepared, initial_noise=noise)
        inputs = captured["inputs"]
        ids = inputs["input_ids"]
        image_token = policy.adapter.model.model.vlm.config.image_token_id
        if (
            tuple(ids.shape[:1]) != (1,)
            or ids.shape[1] >= 1024
            or int((ids == image_token).sum()) != 768
        ):
            raise ValueError(
                "Reference needs all 768 image tokens and an untruncated prefix below 1024"
            )
        if captured["noise"].dtype != torch.bfloat16 or not torch.equal(
            captured["noise"].cpu(), noise
        ):
            raise ValueError("Student did not consume the exact shared CPU BF16 noise")
        normalized = captured["normalized_actions"]
        records = {
            key + ".npy": export_tensor(directory / (key + ".npy"), value)
            for key, value in inputs.items()
        }
        for name, value in (
            ("vision_input.fp16", captured["vision_input"]),
            ("vision_features.fp16", captured["vision_features"]),
            ("action_mask.bf16", captured["action_mask"].to(torch.bfloat16)),
        ):
            records[name] = export_tensor(directory / name, value)
        records.update(export_normalized(directory, normalized))
        np.save(directory / "actions.npy", actions, allow_pickle=False)
        write_json(directory / "actions.json", {"actions": actions.tolist(), "shape": [50, 14]})
        export_golden(directory, captured, request, image_names, policy.package)
        case = {
            "directory": directory.name,
            "request": file_record(directory / "source-request.json"),
            "native_request": file_record(directory / "native-request.json"),
            "images": image_records,
            "prefix_len": int(ids.shape[1]),
            "native_bucket": 896 if ids.shape[1] <= 896 else 1024,
            "tensors": records,
            "actions": file_record(directory / "actions.npy"),
            "diagnostic_elapsed_ms": diagnostic_ms,
            "is_latency_benchmark": False,
            "adapter_calls": captured["adapter_calls"],
            "vision_calls": captured["vision_calls"],
        }
        if boundaries is not None:
            from tools.scripts.snapflow_boundaries import export_boundaries

            case["layer_boundaries"] = export_boundaries(directory / "boundaries", boundaries)
        write_json(directory / "case.json", case)
        cases.append(case)
    record = {
        "schema_version": 1,
        "kind": "snapflow_native_reference",
        "status": "reference_complete",
        "created_at_utc8": utc8_now(),
        "source": policy.package.identity,
        "checkpoint_manifest": file_record(policy.package.path / "manifest.json"),
        "bundle_sha256": bundle_sha,
        "reference": policy.describe(),
        "target_time": target_time,
        "vision_engine": engine_record,
        "vision_input_precision": "processor_float32_to_fp16",
        "prefix_backend": "pytorch_bf16",
        "normalized_action_precision": "actual_sampler_dtype_preserved_in_npy",
        "sampling": {"method": "snapflow1", "steps": 1},
        "noise": {
            "file": "noise.bf16",
            **noise_record,
            "generator": "provided_bf16_bytes" if args.noise_bf16 else "torch_cpu_bf16",
            "seed": None if args.noise_bf16 else args.seed,
        },
        "runtime": {
            "opendm_revision": OPENDM_REVISION,
            "exporter": file_record(Path(__file__)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tensorrt": tensorrt.__version__,
            "gpu": torch.cuda.get_device_name(policy.device),
        },
        "cases": cases,
        "fixed_input_parity": "pending",
        "quality": "not_evaluated",
        "notes": [
            "TRT vision substitution is diagnostic; this is not the all-PyTorch quality reference.",
            "Native bucket padding and AOT attention may have numerical differences from eager PyTorch.",
            "BF16 weights/noise do not imply BF16 normalized outputs: public action projection executes FP32.",
            "rounded_reference_actions.bf16 is a diagnostic cast only; primary comparison uses normalized_actions.npy.",
            "Use each case manifest.json with the existing CPU verify-golden command before action comparison.",
            "No runtime, bundle manifest, validation status or parity threshold is modified.",
        ],
    }
    write_json(output / "reference.json", record)
    write_json(
        output / "status.json",
        {"status": "reference_complete", "created_at_utc8": utc8_now()},
    )
    return output / "reference.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--opendm-source", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--request",
        type=Path,
        help="One captured request.json with relative image paths",
    )
    inputs.add_argument(
        "--requests", type=Path, help="Captured request directory containing index.json"
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument(
        "--bundle",
        type=Path,
        help="Optional candidate; validates inventory and binds exact identity",
    )
    parser.add_argument(
        "--vision-engine",
        type=Path,
        help="Existing FP16 engine; required without --bundle",
    )
    parser.add_argument(
        "--noise-bf16",
        type=Path,
        help="Existing 3200-byte CPU BF16 noise, otherwise generated and exported",
    )
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--layer-boundaries",
        action="store_true",
        help="Observe first prefix/suffix layer and selected KV boundaries for diagnosis",
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    print(run(parse_args()))
