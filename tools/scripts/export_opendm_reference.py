#!/usr/bin/env python3
"""Export real OpenDM fast-runtime inputs/actions for a native parity comparison.

This produces reference evidence only, never a bundle validation PASS. Run inside
the pinned Torch/CUDA/TensorRT builder environment with a registered base model.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from dexinf.artifacts import contained_file, file_record, read_json, utc8_now, write_json
from dexinf.integrations.opendm.source import OPENDM_REVISION, resolve_source
from dexinf.models import resolve_model


def select_requests(root: Path, *, split: str, limit: int) -> list[tuple[Path, dict]]:
    """Select real requests in their recorded order; never synthesize samples."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    index = json.loads((root / "index.json").read_text())
    if (
        not isinstance(index, list)
        or any(not isinstance(item, str) for item in index)
        or len(index) != len(set(index))
    ):
        raise ValueError("Request index must contain unique relative paths")
    selected = []
    for relative in index:
        path = contained_file(root, relative)
        request = read_json(path)
        if request.get("split") == split:
            selected.append((path, request))
            if len(selected) == limit:
                return selected
    raise ValueError(f"Need {limit} actual {split} requests, found {len(selected)}")


def native_request(
    request: dict, cameras: list[str], image_names: list[str], request_id: str
) -> dict:
    if len(image_names) != len(cameras):
        raise ValueError("Request image count differs from registered camera order")
    # The initial native request schema does not carry these prompt overrides.
    if (
        request.get("robot_type") not in (None, "franka")
        or str(request.get("speed", "0.5")) != "0.5"
        or request.get("control_mode") is not None
    ):
        raise ValueError("Native comparison cannot discard nondefault prompt metadata")
    return {
        "schema_version": 1,
        "request_id": request_id,
        "instruction": request["text"],
        "state": request["states"],
        "images": {camera: {"path": name} for camera, name in zip(cameras, image_names)},
    }


def export_tensor(path: Path, tensor) -> dict:
    import numpy as np
    import torch

    value = tensor.detach().cpu().contiguous()
    if path.suffix == ".bf16":
        if value.dtype != torch.bfloat16:
            raise ValueError("BF16 evidence must preserve an actual BF16 tensor")
        value.view(torch.uint16).numpy().astype("<u2", copy=False).tofile(path)
    elif path.suffix == ".fp16":
        if value.dtype != torch.float16:
            raise ValueError("FP16 evidence must preserve an actual FP16 tensor")
        value.numpy().astype("<f2", copy=False).tofile(path)
    else:
        np.save(
            path,
            value.float().numpy() if value.dtype == torch.bfloat16 else value.numpy(),
            allow_pickle=False,
        )
    return {**file_record(path), "shape": list(value.shape), "dtype": str(value.dtype)}


def existing_vision_resolver(engine_path: Path, camera_count: int):
    """Override only auto-build routing; the actual runtime validates the engine."""
    expected = engine_path.resolve(strict=True)

    def require_existing(*, checkpoint, engine_path, num_images, force_rebuild=False):
        if (
            force_rebuild
            or num_images != camera_count
            or engine_path is None
            or Path(engine_path).resolve(strict=True) != expected
        ):
            raise ValueError(
                "Reference runtime may only load the explicitly supplied vision engine"
            )
        return expected

    return require_existing


def run(args) -> Path:
    import numpy as np
    import torch
    import tensorrt
    from PIL import Image

    output = args.output.expanduser().absolute()
    if output.exists():
        raise ValueError(f"Refusing to overwrite reference output: {output}")
    upstream = resolve_source(args.opendm_source)
    if upstream is None:
        raise ValueError("--opendm-source must identify the pinned OpenDM checkout")
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if (name == "opendm" or name.startswith("opendm.")) and origin:
            if not Path(origin).resolve().is_relative_to(upstream):
                raise ValueError("An OpenDM module from a different checkout is already loaded")
    sys.path.insert(0, str(upstream))
    source = resolve_model(args.model)
    definition = source.definition
    if definition["sampling"] != {"method": "legacy_euler", "steps": 10}:
        raise ValueError("This oracle loads registered 10-NFE base models, not SnapFlow exports")
    selected = select_requests(args.requests.resolve(), split=args.split, limit=args.limit)
    if not args.vision_engine.is_file():
        raise ValueError("An existing vision engine is required; this tool does not build engines")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"status": "running", "created_at_utc8": utc8_now()})
    model_name = definition["model_id"].removeprefix("dm05-")
    exp = importlib.import_module(f"playground.dm05_{model_name}").DM05Exp()
    exp.task = "inference"
    exp.model_config.model_name_or_path = str(source.path)
    exp.model_config.chunk_size = definition["chunk_size"]
    config = exp.inference_config
    config.backend = "fast"
    config.diffusion_steps = 10
    config.output_action_dim = definition["action_dim"]
    config.vision_trt_engine_path = str(args.vision_engine.resolve())
    config.prefix_seq_len_buckets = args.prefix_buckets
    # OpenDM's normal entrypoint may auto-build a missing/mismatched vision
    # engine. Override that routing only: the real TRT runner still deserializes,
    # validates IO and checks the loaded engine identity.
    with patch(
        "opendm.infer.dm05_trt_utils.ensure_dm05_fast_inference_engine",
        existing_vision_resolver(args.vision_engine, len(definition["cameras"])),
    ):
        exp._initialize_inference_runtime()
    runtime = config.fast_runtime
    vision_record = file_record(args.vision_engine)
    if runtime.vision_trt_runner.engine_identity != {
        "sha256": vision_record["sha256"],
        "bytes": vision_record["size_bytes"],
    }:
        raise ValueError("Loaded vision bytes differ from the recorded artifact")
    if runtime.noise_dtype != torch.bfloat16:
        raise ValueError("Fixed-noise reference requires the public BF16 base runtime")
    shape = (1, definition["chunk_size"], 32)
    noise = torch.randn(
        shape,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        device="cpu",
        dtype=torch.bfloat16,
    )
    noise_record = export_tensor(output / "noise.bf16", noise)
    noise_cuda = noise.to(config.device)
    captures = runtime.startup_capture_count
    cases = []
    for index, (path, request) in enumerate(selected):
        case_name = f"case-{index:03d}"
        directory = output / case_name
        directory.mkdir()
        if not isinstance(request.get("images"), list) or len(request["images"]) != len(
            definition["cameras"]
        ):
            raise ValueError("Real request camera count differs from the selected model")
        images, image_names, image_records = [], [], []
        for i, relative in enumerate(request["images"]):
            image_path = contained_file(path.parent, relative)
            image_name = f"image-{i}{image_path.suffix.lower()}"
            shutil.copyfile(image_path, directory / image_name)
            with Image.open(image_path) as im:
                images.append(im.convert("RGB"))
            image_names.append(image_name)
            image_records.append(
                {"source": str(image_path), "file": image_name, **file_record(image_path)}
            )
        shutil.copyfile(path, directory / "source-request.json")
        if model_name == "libero":
            write_json(
                directory / "native-request.json",
                native_request(request, definition["cameras"], image_names, case_name),
            )
        raw = config._prepare_model_input(
            text=request["text"],
            images=images,
            states=request["states"],
            robot_type=request.get("robot_type"),
            speed=request.get("speed"),
            control_mode=request.get("control_mode"),
        )
        original_state = raw["state"].copy()
        metadata = copy.deepcopy(raw["meta_data"])
        transformed = config.input_transform(raw)
        length = transformed["input_ids"].shape[1]
        expected_images = len(images) * config.fast_mm_tokens_per_image
        if int((transformed["input_ids"] == config.fast_image_token_id).sum()) != expected_images:
            raise ValueError("Request image tokens were truncated")
        if length >= min(exp.trainer_config.model_max_length, runtime.prefix_len):
            raise ValueError("Request reaches tokenizer truncation limit; inspect the full prompt")
        action_mask = torch.zeros((1, 1, 32), device=config.device, dtype=torch.bfloat16)
        action_mask[..., : definition["action_dim"]] = 1
        records = {
            key: export_tensor(directory / f"{key}.npy", transformed[key])
            for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values")
        }
        # TRT vision input uses FP16; retain the original transformed FP32 pixels too.
        records["pixel_values_fp16"] = export_tensor(
            directory / "pixel_values.fp16", transformed["pixel_values"].half()
        )
        records["action_mask"] = export_tensor(directory / "action_mask.bf16", action_mask)
        with runtime._precision_context():
            normalized = runtime.infer(
                images=transformed["pixel_values"],
                input_ids=transformed["input_ids"],
                attention_mask=transformed["attention_mask"],
                token_type_ids=transformed["token_type_ids"],
                diffusion_input_noise=noise_cuda,
                diffusion_steps=10,
                action_mask=action_mask,
            )
        torch.cuda.synchronize()
        if tuple(normalized.shape) != shape or not torch.isfinite(normalized).all():
            raise ValueError("OpenDM returned an invalid full normalized action chunk")
        records["normalized_actions"] = export_tensor(
            directory / "normalized_actions.npy", normalized[0].float()
        )
        records["normalized_actions_bf16"] = export_tensor(
            directory / "normalized_actions.bf16", normalized[0]
        )
        cropped = normalized.float().cpu().numpy()[0, :, : definition["action_dim"]].copy()
        denormalized = config.output_transform(
            {
                "action": cropped,
                "state": raw["state"] if config.use_transformed_state else original_state,
                "meta_data": metadata,
            }
        )["action"]
        if (
            denormalized.shape != (definition["chunk_size"], definition["action_dim"])
            or not np.isfinite(denormalized).all()
        ):
            raise ValueError("Invalid denormalized action chunk")
        np.save(directory / "denormalized_actions.npy", denormalized, allow_pickle=False)
        write_json(directory / "denormalized_actions.json", {"actions": denormalized.tolist()})
        records["denormalized_actions"] = {
            **file_record(directory / "denormalized_actions.npy"),
            "shape": list(denormalized.shape),
            "dtype": str(denormalized.dtype),
        }
        case = {
            "directory": case_name,
            "source_request": str(path),
            "source_request_record": file_record(path),
            "task": request.get("task"),
            "source_row": request.get("source_row"),
            "images": image_records,
            "prefix_len": length,
            "bucket": runtime._select_graph_profile(length).bucket_len,
            "tensors": records,
        }
        write_json(directory / "case.json", case)
        cases.append(case)
        print(
            json.dumps({"case": case_name, "prefix_len": length, "bucket": case["bucket"]}),
            flush=True,
        )
    if runtime.dynamic_fallback_count or runtime.startup_capture_count != captures:
        raise ValueError("Reference used an unexpected fallback or graph recapture")
    from opendm.infer import dm05_infer

    evidence = {
        "schema_version": 1,
        "kind": "opendm_fixed_noise_reference",
        "created_at_utc8": utc8_now(),
        "status": "reference_complete",
        "scope": "fixed-input numerical reference; no native parity or closed-loop quality verdict",
        "source": source.identity,
        "definition": definition,
        "effective_config": source.effective_config,
        "opendm_revision": OPENDM_REVISION,
        "runtime_source": file_record(Path(dm05_infer.__file__)),
        "script": file_record(Path(__file__)),
        "backend": "bf16_fast",
        "vision_engine": {"path": str(args.vision_engine.resolve()), **vision_record},
        "noise": {
            "file": "noise.bf16",
            **noise_record,
            "seed": args.seed,
            "generator": "torch.Generator(device='cpu'); torch.randn(shape,dtype=torch.bfloat16)",
            "byte_order": "little",
            "shared_across_cases": True,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tensorrt": tensorrt.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
        "diffusion_steps": 10,
        "prefix_buckets": list(runtime.prefix_seq_len_buckets),
        "graph_captures": captures,
        "dynamic_fallbacks": runtime.dynamic_fallback_count,
        "cases": cases,
    }
    write_json(output / "reference.json", evidence)
    write_json(
        output / "status.json",
        {"status": "reference_complete", "created_at_utc8": utc8_now(), "cases": len(cases)},
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opendm-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--vision-engine", type=Path, required=True)
    parser.add_argument(
        "--prefix-buckets",
        type=int,
        nargs="+",
        help="Override OpenDM's camera-aware default buckets",
    )
    parser.add_argument("--split", choices=["validation", "calibration"], default="validation")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch

    with torch.inference_mode():
        print(run(args))


if __name__ == "__main__":
    main()
