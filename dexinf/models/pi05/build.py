"""PI0.5 offline orchestration; the frontend remains free of model build logic."""

from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from dexinf.build.options import family_defaults
from dexinf.models.registry import get_adapter


def build_request(request, context):
    adapter = get_adapter("pi05")
    values = family_defaults(adapter, request.options)
    alias_device = request.options.get("pi05_build_device")
    if context.device is not None and alias_device is not None and context.device != alias_device:
        raise ValueError("Conflicting build device and PI0.5 build device")
    if any(key in request.target["expected_metadata"] for key in ("cuda", "tensorrt")):
        raise ValueError(
            "PI0.5 explicit toolchain version requests are not implemented; recorded build provenance remains mandatory"
        )
    values["pi05_build_device"] = context.device or values["pi05_build_device"]
    args = SimpleNamespace(
        **values,
        command=request.operation,
        plan=adapter.recipe(request.recipe).alias,
        target=request.target["name"],
        out=str(request.out),
        dry_run=context.dry_run,
        build_python=context.python_executable or sys.executable,
    )
    if not hasattr(args, "runtime_source"):
        args.runtime_source = None
    return optimize(args, request.source)


def optimize(args, source):
    modes = {
        ("nvidia/rtx4090d", "bf16_mixed"): ("89", "bf16", "rust"),
        ("nvidia/thor", "bf16_mixed"): ("110", "bf16", "rust"),
        ("nvidia/thor", "thor_fp8"): ("110", "thor_fp8", "rust"),
    }
    if (args.target, args.plan) not in modes:
        raise ValueError(
            "PI0.5 supports bf16_mixed on nvidia/rtx4090d or nvidia/thor, "
            "and thor_fp8 on nvidia/thor"
        )
    native_arch, native_precision, runtime = modes[args.target, args.plan]
    requested_runtime = args.pi05_runtime
    required_runtime = "rust" if runtime == "rust" else "python"
    if requested_runtime is not None and requested_runtime != required_runtime:
        product = "Thor" if args.target == "nvidia/thor" else "RTX 4090D"
        raise ValueError(f"PI0.5 {product} requires --pi05-runtime {required_runtime}")
    if args.target == "nvidia/thor" and (
        args.pi05_prefix_tokens != 968
        or args.pi05_vision_trt_plan
        or args.pi05_prefix_trt_plan
        or args.pi05_student_checkpoint
    ):
        raise ValueError(
            "PI0.5 Thor Rust build requires 968 tokens and its own vision/calibration assets"
        )
    thor_options = (args.pi05_flashrt_root, args.pi05_calibration_images)
    if native_precision != "thor_fp8" and any(thor_options):
        raise ValueError("PI0.5 Thor assets require --plan thor_fp8 --target nvidia/thor")
    if args.pi05_sampling_mode != "legacy_euler_t10" and (
        runtime != "rust" or not args.pi05_auto_build
    ):
        raise ValueError("PI0.5 non-legacy sampling requires the Rust auto-build")
    if args.pi05_sampling_mode == "snapflow1":
        if not args.pi05_student_checkpoint:
            raise ValueError("PI0.5 snapflow1 requires --pi05-student-checkpoint")
    elif args.pi05_student_checkpoint:
        raise ValueError("--pi05-student-checkpoint requires --pi05-sampling-mode snapflow1")
    if args.pi05_sampling_mode == "raw_euler_steps":
        if args.pi05_sampling_steps is None or not 1 <= args.pi05_sampling_steps <= 10:
            raise ValueError("raw_euler_steps requires --pi05-sampling-steps from 1 through 10")
    elif args.pi05_sampling_steps is not None:
        raise ValueError("--pi05-sampling-steps requires --pi05-sampling-mode raw_euler_steps")
    if args.pi05_vision_trt_plan and args.pi05_prefix_tokens == 968:
        raise ValueError("PI0.5 batch-2 vision TRT requires 712 or 544 prefix tokens")
    if runtime != "rust" and (
        args.pi05_prefix_tokens != 968
        or args.pi05_vision_trt_plan
        or args.pi05_prefix_trt_plan
        or args.pi05_student_checkpoint
    ):
        raise ValueError("PI0.5 compact/student/TRT asset options require the SM89 Rust build")
    if not args.pi05_auto_build:
        raise ValueError("PI0.5 optimization requires --pi05-auto-build to produce a native bundle")
    if not args.openpi_source:
        raise ValueError("PI0.5 --pi05-auto-build needs --openpi-source")
    if runtime == "rust" and not args.runtime_source:
        checkout = Path(__file__).resolve().parents[3]
        if (checkout / "Cargo.toml").is_file():
            args.runtime_source = str(checkout)
        else:
            raise ValueError("PI0.5 optimization requires --runtime-source for the Cargo workspace")
    if runtime == "rust" and (not args.pi05_sentencepiece_source or not args.pi05_libjpeg_source):
        raise ValueError(
            "PI0.5 optimization requires --pi05-sentencepiece-source and --pi05-libjpeg-source"
        )
    if args.dry_run:
        plan = {
            "model": str(source.path),
            "model_id": source.model_id,
            "plan": args.plan,
            "target": args.target,
            "output": args.out,
            "status": "planned-execution-bundle",
            "quality_validation": "pending",
            "runtime": "pi05-rust-libtorch",
            "sampling_mode": args.pi05_sampling_mode,
            "sampling_steps": args.pi05_sampling_steps,
            "prefix_tokens": args.pi05_prefix_tokens,
            "input_text_slots": 200,
            "max_valid_text_tokens": 32 if args.pi05_prefix_tokens == 544 else 200,
            "oversize_behavior": "reject",
        }
        plan["prebuilt_trt_assets"] = {
            "vision": args.pi05_vision_trt_plan,
            "prefix_mlp": args.pi05_prefix_trt_plan,
            "new_quality_validation_required": bool(
                args.pi05_vision_trt_plan or args.pi05_prefix_trt_plan
            ),
        }
        if args.pi05_student_checkpoint:
            plan["student_checkpoint"] = str(
                Path(args.pi05_student_checkpoint).expanduser().absolute()
            )
        plan["build_steps"] = [
            "converter_pin_verification",
            "official_pytorch_conversion",
            "conversion_verification",
            "torchscript_vision_export",
            "independent_saved_vision_verification",
            f"sm{native_arch}_native_build",
            "candidate_bundle_assembly",
        ]
        if runtime == "rust":
            plan["build_steps"] += [
                "libtorch_model_build",
                "standalone_sentencepiece_build",
                "pillow_jpeg_adapter_build",
                "shared_rust_runtime_build",
                "execution_bundle_assembly",
            ]
        if native_precision == "thor_fp8":
            index = plan["build_steps"].index("candidate_bundle_assembly")
            plan["build_steps"][index:index] = [
                "tensorrt_vision_mlp_fp8",
                "nvfp4_activation_calibration",
            ]
            plan["required_thor_inputs"] = ["--pi05-flashrt-root", "--pi05-calibration-images"]
        native_source = Path(__file__).resolve().parents[3] / "runtime/native/pi05/expert_qkv.cu"
        plan["native_sources_present"] = native_source.is_file()
        plan["requires_source_checkout"] = not native_source.is_file()
        plan["scratch_dir"] = args.pi05_scratch_dir or str(
            Path(args.out).expanduser().absolute().parent
        )
        if runtime == "rust":
            plan["runtime_source"] = args.runtime_source
            plan["requires_runtime_source_checkout"] = True
        return plan
    # Preserve the venv interpreter symlink: resolving it can discard
    # pyvenv.cfg and silently run the system Python instead.
    build_python = Path(args.build_python).expanduser().absolute()
    if not build_python.is_file() or not os.access(build_python, os.X_OK):
        raise ValueError("PI0.5 --build-python must be an executable Python interpreter")
    if not args.pi05_lerobot_source:
        raise ValueError(
            "PI0.5 --pi05-auto-build needs --pi05-lerobot-source for the pinned LeRobot dependency"
        )
    module_root = Path(__file__).resolve().parents[3]
    openpi_root = Path(args.openpi_source).expanduser().resolve()
    env = os.environ.copy()
    # A wheel lives inside site-packages. Putting that whole directory
    # on PYTHONPATH would leak frontend torch/numpy/transformers into
    # the selected build venv. A source checkout is safe to expose;
    # a wheel must be installed independently in the build venv.
    search = [str(openpi_root / "src"), str(openpi_root / "packages/openpi-client/src")]
    if (module_root / "pyproject.toml").is_file():
        search.insert(0, str(module_root))
    from dexinf.models.pi05.upstream import verify_lerobot

    lerobot_root = Path(args.pi05_lerobot_source).expanduser().resolve()
    verify_lerobot(lerobot_root)
    search.append(str(lerobot_root))
    env["PYTHONPATH"] = os.pathsep.join(search)
    from dexinf.artifacts import canonical_digest
    from dexinf.models.pi05.source_identity import source_hashes

    module = (
        "dexinf.models.pi05.building.auto_build_rust"
        if runtime == "rust"
        else "dexinf.models.pi05.building.auto_build"
    )
    command = [
        str(build_python),
        "-m",
        module,
        "--raw",
        str(source.path),
        "--openpi",
        str(openpi_root),
        "--expected-source-map-digest",
        canonical_digest(source_hashes()),
        "--device",
        args.pi05_build_device,
        "--nvcc",
        args.pi05_nvcc,
        "--cxx",
        args.pi05_cxx,
        "--out",
        str(Path(args.out).expanduser().absolute()),
    ]
    if runtime == "python_ctypes":
        command += ["--arch", native_arch, "--precision", native_precision]
    for option, value in (
        ("scratch", args.pi05_scratch_dir),
        ("student-checkpoint", args.pi05_student_checkpoint),
        ("vision-trt-plan", args.pi05_vision_trt_plan),
        ("prefix-trt-plan", args.pi05_prefix_trt_plan),
    ):
        if value:
            command += ["--" + option, str(Path(value).expanduser().absolute())]
    if args.pi05_builder_image:
        command += ["--builder-image", args.pi05_builder_image]
    if runtime == "rust":
        for option, value in (
            ("runtime-source", args.runtime_source),
            ("sentencepiece-source", args.pi05_sentencepiece_source),
            ("libjpeg-source", args.pi05_libjpeg_source),
        ):
            command += ["--" + option, str(Path(value).expanduser().absolute())]
        command += [
            "--cuda-target",
            f"sm_{native_arch}",
            "--precision",
            native_precision,
            "--cargo",
            args.pi05_cargo,
            "--prefix-tokens",
            str(args.pi05_prefix_tokens),
            "--sampling-mode",
            args.pi05_sampling_mode,
        ]
        if args.pi05_sampling_steps is not None:
            command += ["--sampling-steps", str(args.pi05_sampling_steps)]
        if args.pi05_cargo_offline:
            command.append("--offline")
    for flag, value in (
        ("--flashrt-root", args.pi05_flashrt_root),
        ("--calibration-images", args.pi05_calibration_images),
    ):
        if value:
            command += [flag, str(Path(value).expanduser().absolute())]
    from dexinf.build.process import run_build

    built = run_build(command, env=env)
    if built.returncode:
        raise RuntimeError("PI0.5 build interpreter failed: " + built.stderr.strip()[-2000:])
    lines = built.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError("PI0.5 build interpreter returned no receipt")
    result = json.loads(lines[-1])
    return {
        "bundle": args.out,
        "model_id": source.model_id,
        "status": "candidate",
        "validated_quality": False,
        "runtime": result.get("runtime", "python_ctypes"),
        "effective_weight_sha256": result["effective_weight_sha256"],
        "content_sha256": result["content_sha256"],
    }
