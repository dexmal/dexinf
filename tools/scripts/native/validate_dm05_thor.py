#!/usr/bin/env python3
"""Fixed-tensor Thor FP8 parity against dexinf-thor (no task-score claims).

Run reference and native phases separately, so they do not contend for memory.
The NPZ records the actual BF16 noise, not merely a generator seed.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexinf.artifacts import contained_file, file_record, hash_file, load_bundle
from dexinf.models import get_definition


ABI_VERSION = 11
INSTRUCTION = (
    "put the white mug on the left plate and put the yellow and white mug on the right plate"
)


def bundle_context(path):
    """Verify the actual inventory before deriving any diagnostic dimensions."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    root = Path(path).resolve()
    manifest = load_bundle(root, require_parity=False)
    if manifest["family"] != "dm05" or manifest["plan"] != "thor_fp8":
        raise ValueError("validation requires a DM05 thor_fp8 bundle")
    config_path = manifest["runtime"]["dm05"]["config"]
    config = tomllib.loads(contained_file(root, config_path).read_text())
    definition = get_definition(manifest["model_id"])
    declared = manifest.get("definition")
    if declared is not None and (
        declared.get("model_id") != definition["model_id"]
        or declared.get("robot_prompt_label", definition["robot_prompt_label"])
        != definition["robot_prompt_label"]
    ):
        raise ValueError("bundle prompt contract differs from its model definition")
    for key, expected in {
        "chunk_size": definition["chunk_size"],
        "image_keys": definition["cameras"],
        "output_action_dim": definition["action_dim"],
        "add_state": definition["add_state"],
        "thorFP8": True,
    }.items():
        if config.get(key) != expected:
            raise ValueError(f"bundle runtime {key} differs from its model definition")
    mode, steps = config["sampling_mode"], config["diffusion_steps"]
    if (mode, steps) not in (("snapflow1", 1), ("legacy_euler", 10)):
        raise ValueError("expected SnapFlow single step or legacy Euler ten steps")
    if mode == "snapflow1":
        checkpoint_path = manifest["runtime"]["dm05"].get(
            "checkpoint_manifest",
            config.get(
                "checkpoint_manifest", config["model_dir"] + "/dm05_checkpoint_manifest.json"
            ),
        )
        if checkpoint_path not in manifest["files"]:
            raise ValueError("SnapFlow validation requires an inventoried checkpoint manifest")
        checkpoint = json.loads(contained_file(root, checkpoint_path).read_text())
        if checkpoint.get("kind") == "model_package":
            raise ValueError(
                "Thor reference validation does not support public model_package "
                "students: the service uses native sampling mode 2 (FP32 action "
                "projection/update), which this historical reference does not cover"
            )
    native_sampling_mode = int(mode == "snapflow1")
    buckets = config["prefix_buckets"]
    if not buckets or buckets != sorted(set(buckets)):
        raise ValueError("bundle prefix_buckets must be nonempty, sorted and unique")
    assets = {}
    for key in ("weight_pack", "thor_fp8_weight_pack", "vision_engine"):
        relative = config[key]
        if relative not in manifest["files"]:
            raise ValueError(f"bundle does not inventory {key}")
        assets[key] = contained_file(root, relative)
    return {
        "root": root,
        "manifest": manifest,
        "config": config,
        "assets": assets,
        "definition": definition,
        "identity": {
            "bundle_sha256": hash_file(root / "manifest.json"),
            "model_id": manifest["model_id"],
            "robot_prompt_label": definition["robot_prompt_label"],
            "chunk_size": definition["chunk_size"],
            "action_dim": definition["action_dim"],
            "state_dim": definition["state_dim"],
            "cameras": definition["cameras"],
            "sampling_mode": mode,
            "native_sampling_mode": native_sampling_mode,
            "diffusion_steps": steps,
            "buckets": buckets,
        },
    }


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def read_fixtures(output, context):
    path = output / "fixtures.json"
    manifest = json.loads(path.read_text())
    if manifest.get("status") != "ready" or manifest.get("identity") != context["identity"]:
        raise ValueError("fixtures belong to a different bundle/configuration or are incomplete")
    for name, record in manifest["files"].items():
        if file_record(contained_file(output, name)) != record:
            raise ValueError(f"fixture changed: {name}")
    return manifest


def report_identity(output, context):
    return {
        **context["identity"],
        "fixtures_sha256": hash_file(output / "fixtures.json"),
    }


def reference_identity(args):
    """Bind reference weights, calibration and code to this invocation."""
    source_files = args.context["manifest"]["source"]["files"]
    records = {}
    for name in (
        "model.safetensors",
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
    ):
        records[name] = file_record(args.checkpoint / name)
        if records[name] != source_files[name]:
            raise ValueError(f"reference checkpoint differs from bundle source: {name}")
    sources = {
        str(path.relative_to(args.reference)): file_record(path)
        for path in sorted((args.reference / "opendm").rglob("*"))
        if path.suffix in {".py", ".cpp", ".cu", ".h", ".cuh", ".json"}
    }
    if not sources:
        raise ValueError("--reference must contain the opendm reference source")
    revision = subprocess.run(
        ["git", "-C", str(args.reference), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    preprocess_library = None
    if args.reference_preprocess == "rust":
        path = Path(
            os.environ.get(
                "DEXINF_PREPROCESS_LIBRARY",
                args.reference / "rust/target/release/libdexinf_preprocess.so",
            )
        )
        preprocess_library = file_record(path)
    return {
        "preprocess_library": preprocess_library,
        "checkpoint": records,
        "calibration": file_record(args.calibration),
        "reference_revision": revision.stdout.strip(),
        "reference_sources": sources,
        "preprocess": args.reference_preprocess,
        "images": [file_record(path) for path in args.images],
    }


def initialize_reference(config, args):
    """Compose reference modules without the old server's LIBERO-only gate.

    RoboTwin2 uses its fourteen-dimensional q01/q99 contract and absolute qpos
    outputs. The T0 LIBERO checkpoint uses the reference's min/max transforms.
    No native inference or native action result is used to create the oracle.
    """
    import torch
    from transformers import AutoProcessor
    from opendm.data.transforms import (
        ChatTokenization,
        Denormalize,
        NoAugmentationPipeline,
        Normalize,
        Pipeline,
        PixelTransform,
        ToDevice,
        build_snapflow_libero_transforms,
    )
    from opendm.infer.dm05_infer import DM05FastInferRuntime

    cfg = config.inference_config
    cfg.device = torch.device("cuda:0")
    cfg.model = config.model_config.build_model().eval().to(cfg.device)
    if cfg.sampling_mode == "snapflow":
        clip = args.context["config"].get("snapflow_velocity_clip", 20.0)
        if getattr(cfg.model.config, "snapflow_velocity_clip", 20.0) != clip:
            raise ValueError("reference checkpoint velocity clip differs from bundle")
    cfg.use_absolute_action = False  # These public models already return absolute actions.
    cfg.is_history = False
    cfg.default_robot_type = config.input_config.default_robot_type
    cfg.default_state_desc = config.input_config.default_state_desc
    cfg.default_speed = "0.5"
    cfg.default_control_mode = None
    cfg.processor = AutoProcessor.from_pretrained(str(args.checkpoint), trust_remote_code=True)
    cfg.fast_runtime = DM05FastInferRuntime(
        cfg.model,
        vision_trt_engine_path=args.engine,
        prefix_seq_len_buckets=args.buckets,
        diffusion_steps=cfg.diffusion_steps,
        sampling_mode=cfg.sampling_mode,
        is_history=False,
        use_prefix_mlp_fp4=True,
        prefix_mlp_fp4_calibration_path=str(args.calibration),
        suffix_linear_backend="w8a8",
        prefix_attention_dtype="fp16",
        prefix_projection_backend="fp8",
        prefix_projection_scope="both",
    )
    norm_path = str(args.checkpoint / "norm_stats.json")
    stats = json.loads(Path(norm_path).read_text())["norm_stats"]
    max_length = args.context["config"].get("tokenizer_max_length", 1024)
    if args.context["identity"]["chunk_size"] == 10 and "min" in stats["action"]:
        cfg.input_transform, cfg.output_transform = build_snapflow_libero_transforms(
            cfg.processor,
            norm_stats_path=norm_path,
            device=cfg.device,
            max_length=max_length,
        )
    else:
        widths = {
            "state": args.context["identity"]["state_dim"],
            "action": args.context["identity"]["action_dim"],
        }
        if any(
            len(stats[key].get("q01", [])) != width or len(stats[key].get("q99", [])) != width
            for key, width in widths.items()
        ):
            raise ValueError(
                "reference requires the bundle's public q01/q99 normalization contract"
            )
        cfg.input_transform = Pipeline(
            [
                PixelTransform(NoAugmentationPipeline()),
                Normalize(norm_path, ["state"], use_quantiles=True),
                ChatTokenization(
                    cfg.processor,
                    max_length=max_length,
                    image_prompts=cfg.image_prompts,
                    add_state=args.context["definition"]["add_state"],
                    is_history=False,
                    enable_logging=False,
                ),
                ToDevice(device=cfg.device),
            ]
        )
        cfg.output_transform = Pipeline([Denormalize(norm_path, ["action"], use_quantiles=True)])
    cfg.expected_action_dim = cfg.output_action_dim
    cfg._initialize_session()


class Config(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32),
        ("cuda_device", C.c_int32),
        ("weight_pack_path", C.c_char_p),
        ("vision_engine_path", C.c_char_p),
        ("prefix_mlp_engine_paths", C.POINTER(C.c_char_p)),
        ("prefix_mlp_engine_count", C.c_size_t),
        ("prefix_buckets", C.POINTER(C.c_size_t)),
        ("prefix_bucket_count", C.c_size_t),
        ("diffusion_steps", C.c_size_t),
        ("sampling_mode", C.c_uint32),
        ("snapflow_velocity_clip", C.c_float),
        ("prefix_mlp_backend", C.c_uint32),
        ("image_count", C.c_size_t),
        ("chunk_size", C.c_size_t),
        ("thor_fp8", C.c_uint32),
        ("thor_fp8_weight_pack_path", C.c_char_p),
    ]


class Request(C.Structure):
    _fields_ = [
        ("images", C.c_void_p),
        ("images_len", C.c_size_t),
        ("input_ids", C.c_void_p),
        ("prefix_len", C.c_size_t),
        ("attention_mask", C.c_void_p),
        ("token_type_ids", C.c_void_p),
        ("diffusion_noise", C.c_void_p),
        ("diffusion_noise_len", C.c_size_t),
        ("action_mask", C.c_void_p),
        ("action_mask_len", C.c_size_t),
    ]


class Response(C.Structure):
    _fields_ = [
        ("actions", C.c_void_p),
        *[
            (name, C.c_size_t)
            for name in (
                "actions_capacity",
                "actions_len",
                "prefix_bucket",
                "cuda_graph_nodes",
                "suffix_iterations",
                "suffix_layer_executions",
            )
        ],
        ("policy_call_index", C.c_uint64),
        ("cumulative_suffix_iterations", C.c_uint64),
        *[
            (name, C.c_double)
            for name in (
                "model_latency_ms",
                "host_prepare_latency_ms",
                "input_upload_gpu_ms",
                "vision_gpu_ms",
                "graph_gpu_ms",
                "output_copy_gpu_ms",
            )
        ],
    ]


def reference(args):
    sys.path.insert(0, str(args.reference.resolve()))
    sys.modules["kernels"] = None
    os.environ.setdefault("CPATH", "/usr/local/cuda/include")
    os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", "/usr/local/cuda/bin/ptxas")
    os.environ.update(
        {
            "DM05_SUFFIX_CROSS_LAYER_FUSION": "1",
            "DM05_PREFIX_FP8_PACK_FUSED": "0",
            "DM05_PREFIX_INPUT_RMSNORM": "1",
            "DM05_PREFIX_GEGLU_TUNING": "1",
            "DM05_PREFIX_QKNORM_ROPE_CUDA": "1",
            "DM05_PREFIX_NORM_FP4_REGISTER": "1",
            "DM05_PREFIX_POST_FFN_REGISTER": "1",
        }
    )
    import torch
    from PIL import Image, ImageEnhance
    import opendm.infer  # noqa: F401
    from opendm.constants.robot import ActionMode, RobotStateDesc
    from opendm.infer.server import DM05ServerConfig

    config = DM05ServerConfig(logger_level="WARNING")
    config.model_config.model_name_or_path = str(args.checkpoint)
    identity = args.context["identity"]
    chunk = identity["chunk_size"]
    config.model_config.chunk_size = chunk
    config.model_config.vision_attn_implementation = "sdpa"
    config.input_config.add_state = args.context["definition"]["add_state"]
    config.input_config.action_mode = ActionMode.ABSOLUTE
    config.input_config.default_robot_type = args.context["definition"]["robot_prompt_label"]
    config.input_config.default_state_desc = (
        ([RobotStateDesc.JOINT] * 6 + [RobotStateDesc.GRIPPER]) * 2
        if chunk == 50
        else [RobotStateDesc.JOINT] * 6 + [RobotStateDesc.GRIPPER] * 2
    )
    cfg = config.inference_config
    cfg.backend = "fast"
    cfg.preprocess_backend = args.reference_preprocess
    cfg.vision_trt_engine_path = str(args.engine)
    cfg.prefix_seq_len_buckets = args.buckets
    cfg.prefix_attention_dtype = "fp16"
    cfg.prefix_projection_backend = "fp8"
    cfg.prefix_projection_scope = "both"
    cfg.suffix_linear_backend = "w8a8"
    cfg.use_prefix_mlp_fp4 = True
    cfg.prefix_mlp_fp4_calibration_path = str(args.calibration)
    cfg.diffusion_steps = identity["diffusion_steps"]
    cfg.sampling_mode = "snapflow" if identity["sampling_mode"] == "snapflow1" else "legacy_euler"
    cfg.output_action_dim = identity["action_dim"]
    cfg.image_prompts = args.context["definition"]["image_prompts"]

    provenance = reference_identity(args)
    if args.phase == "serve-reference":
        fixtures = read_fixtures(args.output, args.context)
        if fixtures["reference"] != provenance:
            raise ValueError("reference service differs from the fixture producer")
    images = [Image.open(path).convert("RGB") for path in args.images]
    with torch.inference_mode():
        initialize_reference(config, args)
        runtime = cfg.fast_runtime
        if args.full_request_fixture:
            instruction = INSTRUCTION
            sample = cfg._prepare_model_input(
                text=instruction,
                images=images,
                states=[0.0] * identity["state_dim"],
                robot_type=None,
            )
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            noise = torch.randn(1, chunk, 32, dtype=torch.bfloat16, device="cuda")
            captured = {}

            class FixedNoiseRuntime:
                def inference_action(self, **kwargs):
                    for key in (
                        "input_ids",
                        "attention_mask",
                        "token_type_ids",
                        "pixel_values",
                    ):
                        tensor = kwargs[key]
                        captured[key] = tensor.cpu().numpy()
                    output = runtime.infer(
                        images=kwargs.pop("pixel_values"),
                        diffusion_input_noise=noise,
                        **kwargs,
                    )
                    captured["normalized_actions"] = output.float().cpu().numpy()
                    return output

            cfg.session.runtime = FixedNoiseRuntime()
            try:
                predicted = cfg.session.predict(sample)
            finally:
                cfg.session.runtime = runtime
            captured["actions"] = predicted.actions
            if (
                predicted.actions.shape != (chunk, identity["action_dim"])
                or not np.isfinite(predicted.actions).all()
            ):
                raise ValueError("invalid full-request reference actions")
            np.savez(args.output / "full-request-reference.npz", **captured)
            (args.output / "noise.bf16").write_bytes(
                noise.view(torch.uint16).cpu().numpy().tobytes()
            )
            (args.output / "request.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "instruction": instruction,
                        "state": [0.0] * identity["state_dim"],
                        "expected_bundle_sha256": identity["bundle_sha256"],
                        "images": {
                            name: {"path": str(path)}
                            for name, path in zip(identity["cameras"], args.images)
                        },
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                "saved full raw-image request, actual BF16 noise and postprocessed actions",
                flush=True,
            )
        if args.phase == "serve-reference":
            from flask import Flask

            app = Flask(__name__)
            capabilities = {
                **report_identity(args.output, args.context),
                "execution_mode": "reference-fast",
            }
            app.add_url_rule("/v1/infer", "infer", cfg._infer, methods=["POST"])
            app.add_url_rule("/health", "health", lambda: {"status": "ready"})
            app.add_url_rule(
                "/v1/model",
                "model",
                lambda: capabilities,
            )
            app.run(host="127.0.0.1", port=args.port, threaded=False)
            return
        mask = torch.zeros(1, 1, 32, dtype=torch.bfloat16, device="cuda")
        mask[..., : identity["action_dim"]] = 1
        for bucket in args.buckets:
            for case, full, seed in ((0, False, 0), (1, True, 1), (2, False, 29)):
                if case not in args.cases:
                    continue
                sample = cfg._prepare_model_input(
                    text=INSTRUCTION,
                    images=[ImageEnhance.Brightness(im).enhance(1 + case * 0.1) for im in images],
                    states=[0.0] * identity["state_dim"],
                    robot_type=None,
                )
                data = cfg.input_transform(sample)
                target = bucket if full else bucket - 4
                for key in ("input_ids", "attention_mask", "token_type_ids"):
                    value = data[key]
                    assert value.shape[1] <= target
                    data[key] = torch.cat(
                        (value, value[:, -1:].expand(1, target - value.shape[1])), dim=1
                    )
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                noise = torch.randn(1, chunk, 32, dtype=torch.bfloat16, device="cuda")
                output = runtime.infer(
                    images=data["pixel_values"],
                    input_ids=data["input_ids"],
                    attention_mask=data["attention_mask"],
                    token_type_ids=data["token_type_ids"],
                    diffusion_input_noise=noise,
                    diffusion_steps=cfg.diffusion_steps,
                    sampling_mode=cfg.sampling_mode,
                    action_mask=mask,
                ).clone()
                torch.cuda.synchronize()
                result = {
                    key: data[key].cpu().numpy()
                    for key in ("input_ids", "attention_mask", "token_type_ids")
                }
                result.update(
                    images=data["pixel_values"].half().cpu().numpy(),
                    diffusion_noise=noise.float().cpu().numpy(),
                    action_mask=mask.float().cpu().numpy(),
                    actions=output.float().cpu().numpy(),
                )
                path = args.output / f"b{bucket}-case{case}.npz"
                if (
                    result["actions"].shape != (1, chunk, 32)
                    or not np.isfinite(result["actions"]).all()
                ):
                    raise ValueError("invalid reference normalized actions")
                np.savez(path, **result)
                print(f"saved {path}: shape={result['actions'].shape}", flush=True)

        names = [f"b{bucket}-case{case}.npz" for bucket in args.buckets for case in args.cases]
        if args.full_request_fixture:
            names += ["request.json", "noise.bf16", "full-request-reference.npz"]
        write_report(
            args.output / "fixtures.json",
            {
                "status": "ready",
                "identity": identity,
                "cases": args.cases,
                "reference": provenance,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "files": {name: file_record(args.output / name) for name in names},
            },
        )


def native(args):
    read_fixtures(args.output, args.context)
    identity = args.context["identity"]
    library = C.CDLL(str(args.library.resolve()))
    library.dm05_runtime_abi_version.restype = C.c_uint32
    actual_abi = library.dm05_runtime_abi_version()
    if actual_abi != ABI_VERSION:
        raise RuntimeError(
            f"expected DM05 runtime ABI {ABI_VERSION}, got {actual_abi}; "
            "rebuild the diagnostic library from the same source as this script"
        )
    library.dm05_runtime_create.argtypes = [
        C.POINTER(Config),
        C.POINTER(C.c_void_p),
        C.c_char_p,
        C.c_size_t,
    ]
    library.dm05_runtime_infer.argtypes = [
        C.c_void_p,
        C.POINTER(Request),
        C.POINTER(Response),
        C.c_char_p,
        C.c_size_t,
    ]
    library.dm05_runtime_destroy.argtypes = [C.c_void_p]
    library.dm05_runtime_destroy.restype = None
    buckets = (C.c_size_t * len(args.buckets))(*args.buckets)
    config = Config(
        abi_version=ABI_VERSION,
        cuda_device=0,
        weight_pack_path=os.fsencode(args.weights),
        vision_engine_path=os.fsencode(args.engine),
        prefix_mlp_engine_paths=None,
        prefix_mlp_engine_count=0,
        prefix_buckets=buckets,
        prefix_bucket_count=len(buckets),
        diffusion_steps=identity["diffusion_steps"],
        sampling_mode=identity["native_sampling_mode"],
        snapflow_velocity_clip=args.context["config"].get("snapflow_velocity_clip", 20.0),
        prefix_mlp_backend=1,
        image_count=len(identity["cameras"]),
        chunk_size=identity["chunk_size"],
        thor_fp8=1,
        thor_fp8_weight_pack_path=os.fsencode(args.quantized_weights),
    )
    runtime, error = C.c_void_p(), C.create_string_buffer(4096)
    if library.dm05_runtime_create(C.byref(config), C.byref(runtime), error, len(error)):
        raise RuntimeError(error.value.decode())
    report = {
        **report_identity(args.output, args.context),
        "library": file_record(args.library),
        "abi_version": actual_abi,
        "execution_mode": "thorFP8",
        "cases": [],
        "repeats": args.repeats,
    }
    try:
        sequence = [
            bucket
            for repeat in range(args.repeats)
            for bucket in (args.buckets if repeat % 2 == 0 else list(reversed(args.buckets)))
        ]
        for bucket in sequence:
            for case in args.cases:
                path = args.output / f"b{bucket}-case{case}.npz"
                with np.load(path) as archive:
                    arrays = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
                images, ids, mask, types, noise, action_mask = [
                    arrays[key]
                    for key in (
                        "images",
                        "input_ids",
                        "attention_mask",
                        "token_type_ids",
                        "diffusion_noise",
                        "action_mask",
                    )
                ]
                images = images.astype(np.float16)
                ids, mask, types = [a.astype(np.int64) for a in (ids, mask, types)]
                noise = np.ascontiguousarray(noise, dtype=np.float32)
                action_mask = np.ascontiguousarray(action_mask, dtype=np.float32)
                if ids.size != mask.size or ids.size != types.size or action_mask.size != 32:
                    raise ValueError("fixture token/action mask lengths differ")
                if noise.size != identity["chunk_size"] * 32 or arrays["actions"].shape != (
                    1,
                    identity["chunk_size"],
                    32,
                ):
                    raise ValueError("fixture chunk does not match bundle")
                request = Request(
                    images.ctypes.data,
                    images.size,
                    ids.ctypes.data,
                    ids.size,
                    mask.ctypes.data,
                    types.ctypes.data,
                    noise.ctypes.data,
                    noise.size,
                    action_mask.ctypes.data,
                    action_mask.size,
                )
                output = np.empty(identity["chunk_size"] * 32, dtype=np.float32)
                response = Response(actions=output.ctypes.data, actions_capacity=output.size)
                if library.dm05_runtime_infer(
                    runtime, C.byref(request), C.byref(response), error, len(error)
                ):
                    raise RuntimeError(error.value.decode())
                expected = arrays["actions"].reshape(-1)
                if response.actions_len != output.size:
                    raise ValueError("native response length differs from bundle chunk")
                actual = output[: response.actions_len]
                assert actual.shape == expected.shape
                delta = np.abs(actual - expected)
                row = {
                    "case": path.name,
                    "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "finite": bool(np.isfinite(actual).all()),
                    "max_abs": float(delta.max()) if np.isfinite(delta).all() else None,
                    "mean_abs": float(delta.mean()) if np.isfinite(delta).all() else None,
                    "prefix_bucket": response.prefix_bucket,
                    "expected_bucket": bucket,
                    "exact": bool(np.array_equal(actual, expected)),
                    "suffix_iterations": response.suffix_iterations,
                    "suffix_layer_executions": response.suffix_layer_executions,
                }
                report["cases"].append(row)
                np.save(args.output / f"b{bucket}-case{case}-native.npy", actual)
                print(json.dumps(row), flush=True)
    finally:
        library.dm05_runtime_destroy(runtime)
        report["status"] = (
            "passed"
            if len(report["cases"]) == args.repeats * len(args.buckets) * len(args.cases)
            and all(
                row["exact"]
                and row["finite"]
                and row["prefix_bucket"] == row["expected_bucket"]
                and row["suffix_iterations"] == identity["diffusion_steps"]
                and row["suffix_layer_executions"] == 34 * identity["diffusion_steps"]
                for row in report["cases"]
            )
            else "failed"
        )
        write_report(args.output / "parity.json", report)
    if report["status"] != "passed":
        raise AssertionError("thorFP8 requires exact full-action parity; see parity.json")


def full_request(args):
    """Gate raw-image request parity independently of the prepared-tensor gate."""
    read_fixtures(args.output, args.context)
    identity = args.context["identity"]
    reference_path = args.output / "full-request-reference.npz"
    payload = json.loads(args.native_result.read_text())
    with np.load(reference_path) as archive:
        expected = archive["actions"]
    actual = np.asarray(payload["actions"], dtype=np.float32)
    noise_hash = hashlib.sha256((args.output / "noise.bf16").read_bytes()).hexdigest()
    exact = bool(
        actual.shape == expected.shape == (identity["chunk_size"], identity["action_dim"])
        and np.isfinite(actual).all()
        and np.array_equal(actual, expected)
        and payload.get("diagnostic_noise_sha256") == noise_hash
        and payload.get("execution_mode") == "thorFP8"
        and payload.get("bundle_sha256") == identity["bundle_sha256"]
    )
    report = {
        **report_identity(args.output, args.context),
        "status": "passed" if exact else "failed",
        "execution_mode": "thorFP8",
        "scope": "raw PNG images, Rust preprocessing, C++ inference, action denormalization; fixed BF16 noise",
        "exact": exact,
        "shape": list(actual.shape),
        "max_abs": float(np.max(np.abs(actual - expected)))
        if actual.shape == expected.shape
        and np.isfinite(actual).all()
        and np.isfinite(expected).all()
        else None,
        "native_bundle_sha256": payload.get("bundle_sha256"),
        "noise_sha256": noise_hash,
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "native_result_sha256": hashlib.sha256(args.native_result.read_bytes()).hexdigest(),
        "request_sha256": hashlib.sha256((args.output / "request.json").read_bytes()).hexdigest(),
    }
    write_report(args.output / "full-request-parity.json", report)
    print(json.dumps(report, indent=2))
    if not exact:
        raise AssertionError("full raw-request parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "native", "serve-reference", "full-request"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        help="must match the bundle; omitted by default",
    )
    parser.add_argument("--cases", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="native passes with alternating bucket order",
    )
    parser.add_argument("--full-request-fixture", action="store_true")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--native-result", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-preprocess", choices=("python", "rust"), default="rust")
    parser.add_argument("--port", type=int, default=18982)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--quantized-weights", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if (
        not args.cases
        or len(set(args.cases)) != len(args.cases)
        or any(c not in (0, 1, 2) for c in args.cases)
    ):
        parser.error("--cases must be distinct values from 0, 1, 2")
    args.context = bundle_context(args.bundle)
    identity = args.context["identity"]
    if args.buckets is not None and args.buckets != identity["buckets"]:
        parser.error("--buckets must match the current bundle")
    args.buckets = identity["buckets"]
    for flag, role in (
        ("engine", "vision_engine"),
        ("weights", "weight_pack"),
        ("quantized_weights", "thor_fp8_weight_pack"),
    ):
        value = getattr(args, flag)
        path = args.context["assets"][role]
        if value is not None and file_record(value) != file_record(path):
            parser.error(f"--{flag.replace('_', '-')} differs from bundle asset")
        setattr(args, flag, path)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("reference", "serve-reference"):
        for name in ("reference", "checkpoint", "calibration", "images"):
            if not getattr(args, name):
                parser.error(f"{args.phase} requires --{name}")
        if len(args.images) != len(identity["cameras"]):
            parser.error("--images must follow the bundle camera count and order")
        args.reference, args.checkpoint = (
            args.reference.resolve(),
            args.checkpoint.resolve(),
        )
        args.images = [path.resolve(strict=True) for path in args.images]
        if args.phase == "reference" and any(args.output.iterdir()):
            parser.error("reference requires an empty output directory; use a new run directory")
        if args.phase == "serve-reference" and args.full_request_fixture:
            parser.error("serve-reference cannot overwrite the full-request fixture")
        reference(args)
    elif args.phase == "native":
        if args.library is None:
            parser.error("native requires --library")
        # Invalidate a prior success before attempting to load a new library.
        write_report(
            args.output / "parity.json",
            {"status": "failed", "reason": "run incomplete"},
        )
        native(args)
    else:
        if args.native_result is None:
            parser.error("full-request requires --native-result")
        write_report(
            args.output / "full-request-parity.json",
            {"status": "failed", "reason": "run incomplete"},
        )
        full_request(args)


if __name__ == "__main__":
    main()
