"""Assemble a Rust PI0.5 execution bundle from verified candidate assets.

LibTorch/CUDA/Pillow-libjpeg providers remain installed dependencies. Their
resolved numerical-library bytes are bound here and checked by Rust after
warmup. This is not a self-contained container or a cross-GPU binary package.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle
from dexinf.artifacts import hash_file as sha256
from dexinf.models.pi05.building.native import validate_cuda_target, validate_target_contract

PREFIXES = (
    "libpi05-",
    "libtorch",
    "libc10",
    "libjpeg",
    "libcublas",
    "libcudart",
    "libcudnn",
    "libcudss",
    "libcufft",
    "libcurand",
    "libcusolver",
    "libcusparse",
    "libnvrtc",
    "libnvJitLink",
    "libnccl",
    "libnvinfer",
)


def record(path: Path) -> dict:
    return {"sha256": sha256(path), "size_bytes": path.stat().st_size}


def linked(path: Path, library_path: Path | None = None) -> dict[str, Path]:
    env = None
    if library_path is not None:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(library_path.resolve(strict=True))
    text = subprocess.check_output(["ldd", str(path)], text=True, env=env)
    if "not found" in text or "libpython" in text:
        raise ValueError(f"Incomplete or Python-dependent native binary: {path}")
    result = {}
    for line in text.splitlines():
        match = re.match(r"\s*(\S+) => (/.+?) \(0x[0-9a-f]+\)", line)
        if match:
            name, value = match.groups()
            resolved = Path(value).resolve(strict=True)
            if name.startswith(PREFIXES):
                # Mapped-file identity uses the actual basename, not a SONAME
                # alias. Libraries with conflicting resolutions fail below.
                result[resolved.name] = resolved
    return result


def load_trt_plan(path: Path | None, backend: str, candidate_manifest: dict) -> dict | None:
    if path is None:
        return None
    plan = json.loads(path.resolve(strict=True).read_text())
    provenance = plan.get("provenance", {})
    compatible_effective = (
        candidate_manifest.get("frozen_prefix_proof", {}).get("base_effective_weight_sha256")
        if candidate_manifest.get("model_variant") == "snapflow1"
        else candidate_manifest["effective_weight_sha256"]
    )
    if (
        plan.get("schema_version") != 1
        or plan.get("kind") != "pi05-trt-bundle-input"
        or plan.get("backend") != backend
        or provenance.get("kind") != f"pi05-{backend}-trt-provenance"
        or provenance.get("source_model_sha256") != candidate_manifest["source_model_sha256"]
        or provenance.get("effective_weight_sha256") != compatible_effective
        or provenance.get("quality_claim") is not False
        or provenance.get("prefix_tokens") not in (544, 712, 968)
    ):
        raise ValueError(f"PI0.5 {backend} TRT input plan differs")
    if (
        backend == "vision"
        and provenance.get("vision_sha256")
        != candidate_manifest["files"]["vision/pi05-vision.ts"]["sha256"]
    ):
        raise ValueError("PI0.5 vision TRT plan used different candidate vision bytes")

    def verify(value) -> None:
        if isinstance(value, dict):
            if set(("path", "sha256", "size_bytes")).issubset(value):
                source = Path(value["path"]).resolve(strict=True)
                if record(source) != {"sha256": value["sha256"], "size_bytes": value["size_bytes"]}:
                    raise ValueError(f"PI0.5 {backend} TRT asset bytes differ: {source}")
            for item in value.values():
                verify(item)
        elif isinstance(value, list):
            for item in value:
                verify(item)

    verify(plan.get("assets", {}))
    return plan


def verify_trt_plan_composition(
    plans: dict[str, dict], candidate: Path, candidate_manifest: dict
) -> None:
    """Fail closed when prefix calibration used a different vision frontend."""
    prefix = plans.get("prefix")
    if prefix is None:
        return
    calibration_asset = prefix["assets"].get("calibration", {})
    calibration_path = Path(calibration_asset.get("path", "")).resolve(strict=True)
    calibration = json.loads(calibration_path.read_text())
    provenance = prefix["provenance"]
    assets = calibration.get("assets")
    calibration_weights = (
        candidate_manifest.get("frozen_prefix_proof", {}).get("base_weights_sha256")
        if candidate_manifest.get("model_variant") == "snapflow1"
        else candidate_manifest["files"]["model/weights.safetensors"]["sha256"]
    )
    if (
        not isinstance(assets, dict)
        or record(calibration_path)
        != {
            "sha256": provenance.get("calibration", {}).get("sha256"),
            "size_bytes": provenance.get("calibration", {}).get("size_bytes"),
        }
        or calibration.get("effective_vision_precision")
        != provenance.get("effective_vision_precision")
        or assets.get("vision_sha256") != sha256(candidate / "vision/pi05-vision.ts")
        or assets.get("weights_sha256") != calibration_weights
        or not re.fullmatch(r"[0-9a-f]{64}", str(assets.get("library_sha256", "")))
    ):
        raise ValueError("PI0.5 prefix calibration asset identity differs")
    vision = plans.get("vision")
    precision = calibration["effective_vision_precision"]
    if precision == "fp16_tensorrt":
        if vision is None:
            raise ValueError("PI0.5 prefix calibration requires its TensorRT vision frontend")
        vision_provenance = vision["provenance"]
        if (
            assets.get("vision_backend") != "fp16_tensorrt_batch2"
            or assets.get("vision_trt_helper_sha256")
            != vision_provenance.get("helper", {}).get("library", {}).get("sha256")
            or assets.get("vision_trt_engine_sha256")
            != vision_provenance.get("engine", {}).get("sha256")
            or assets.get("vision_sha256") != vision_provenance.get("vision_sha256")
        ):
            raise ValueError("PI0.5 prefix calibration used different TensorRT vision assets")
    elif precision == "frozen_torchscript_mixed_fp32_bf16":
        if (
            vision is not None
            or assets.get("vision_backend") != "bf16_torchscript"
            or any(
                assets.get(key) is not None
                for key in (
                    "vision_trt_helper",
                    "vision_trt_helper_sha256",
                    "vision_trt_engine",
                    "vision_trt_engine_sha256",
                )
            )
        ):
            raise ValueError(
                "PI0.5 prefix calibration used a different TorchScript vision frontend"
            )
    else:
        raise ValueError(f"Unsupported PI0.5 prefix calibration vision precision: {precision!r}")


def build(
    candidate: Path,
    model_native: Path,
    tokenizer_native: Path,
    jpeg_native: Path,
    executable: Path,
    out: Path,
    nvrtc_lib_dir: Path | None = None,
    rust_build_record: Path | None = None,
    vision_trt_plan: Path | None = None,
    prefix_trt_plan: Path | None = None,
    sampling_mode: str | None = None,
    sampling_steps: int | None = None,
    thor_vision_helper: Path | None = None,
    bundle_providers: bool = False,
    provider_source_dir: Path | None = None,
    provider_license_dir: Path | None = None,
) -> dict:
    candidate = candidate.resolve(strict=True)
    manifest = verify_candidate_bundle(candidate)
    variant = manifest.get("model_variant", "base")
    if variant == "snapflow1":
        if sampling_mode not in (None, "snapflow1"):
            raise ValueError("PI0.5 student candidate requires snapflow1 sampling")
        if sampling_steps is not None:
            raise ValueError("--sampling-steps requires --sampling-mode raw_euler_steps")
        sampling = manifest["sampling"]
    elif sampling_mode in (None, "legacy_euler_t10"):
        if sampling_steps is not None:
            raise ValueError("--sampling-steps requires --sampling-mode raw_euler_steps")
        # Absence preserves the old manifest and native-create ABI exactly.
        sampling = None
    elif sampling_mode == "raw_euler_n1":
        if sampling_steps is not None:
            raise ValueError("--sampling-steps requires --sampling-mode raw_euler_steps")
        sampling = {
            "schema_version": 1,
            "mode": "raw_euler_n1",
            "diffusion_steps": 1,
            "current_time": 1.0,
            "target_time": None,
            "velocity_clip": None,
            "internal_action_dim": 32,
            "update": "fp32_separate_mul_add",
        }
    elif sampling_mode == "raw_euler_steps":
        if type(sampling_steps) is not int or not 1 <= sampling_steps <= 10:
            raise ValueError("raw_euler_steps requires integer --sampling-steps from 1 through 10")
        sampling = {
            "schema_version": 1,
            "mode": "raw_euler_steps",
            "diffusion_steps": sampling_steps,
            "current_time": 1.0,
            "target_time": None,
            "velocity_clip": None,
            "internal_action_dim": 32,
            "update": "fp32_separate_mul_add",
        }
    else:
        raise ValueError(f"Unsupported PI0.5 sampling mode: {sampling_mode!r}")
    trt_plans = {
        backend: plan
        for backend, plan in (
            ("vision", load_trt_plan(vision_trt_plan, "vision", manifest)),
            ("prefix", load_trt_plan(prefix_trt_plan, "prefix", manifest)),
        )
        if plan is not None
    }
    verify_trt_plan_composition(trt_plans, candidate, manifest)
    if len(trt_plans) == 2:
        for role in ("helper", "provider"):
            if (
                trt_plans["vision"]["assets"][role]["sha256"]
                != trt_plans["prefix"]["assets"][role]["sha256"]
            ):
                raise ValueError(f"PI0.5 TRT plans require different {role} bytes")
    model = json.loads((model_native / "build-manifest.json").read_text())
    if model["stage_build_manifest_sha256"] != sha256(candidate / "native/build-manifest.json"):
        raise ValueError("Model orchestration was linked against different candidate stages")
    prefix_tokens = model.get("prefix_geometry", {}).get("prefix_tokens")
    if prefix_tokens not in (544, 712, 968):
        raise ValueError("Model build record lacks supported explicit prefix geometry")
    stage_build = json.loads((candidate / "native/build-manifest.json").read_text())
    cuda_target = validate_cuda_target(model.get("target", stage_build.get("target")))
    target_contract = validate_target_contract(cuda_target, stage_build.get("target_contract"))
    if (
        stage_build.get("target") != cuda_target
        or (cuda_target in ("sm_90", "sm_110") and model.get("target_contract") != target_contract)
        or (
            model.get("target_contract") is not None and model["target_contract"] != target_contract
        )
    ):
        raise ValueError("Model build target contract differs")
    thor_mixed = stage_build.get("precision") == "thor_fp8"
    if stage_build.get("precision", "bf16") not in ("bf16", "thor_fp8"):
        raise ValueError("Unsupported PI0.5 execution precision")
    if cuda_target == "sm_110" and (prefix_tokens != 968 or variant != "base" or trt_plans):
        raise ValueError("PI0.5 Thor execution requires base 968-token native assets")
    if cuda_target == "sm_110" and bundle_providers:
        raise ValueError(
            "PI0.5 Thor --bundle-providers is unsupported; use the recorded installed "
            "CUDA 13/LibTorch providers (the portable closure targets CUDA 12)"
        )
    if thor_mixed:
        if cuda_target != "sm_110" or thor_vision_helper is None:
            raise ValueError("PI0.5 Thor FP8 execution requires its native TensorRT helper")
        for name in ("vision/pi05-vision.engine", "vision/build.json", "native/quantization.json"):
            if name not in manifest["files"]:
                raise ValueError(f"PI0.5 Thor execution asset missing: {name}")
        thor_vision_helper = thor_vision_helper.resolve(strict=True)
        helper_build = json.loads(thor_vision_helper.with_name("build-manifest.json").read_text())
        thor_provider = Path(helper_build["provider"]).resolve(strict=True)
        if (
            helper_build.get("scope") != "pi05-thor-vision-runtime-build"
            or helper_build.get("library_sha256") != sha256(thor_vision_helper)
            or helper_build.get("provider_sha256") != sha256(thor_provider)
        ):
            raise ValueError("PI0.5 Thor helper/provider build identity differs")
    elif thor_vision_helper is not None:
        raise ValueError("PI0.5 Thor helper requires thor_fp8 precision")
    for backend, plan in trt_plans.items():
        if plan["provenance"]["prefix_tokens"] != prefix_tokens:
            raise ValueError(f"PI0.5 {backend} TRT/model prefix geometry differs")
        if (
            plan["provenance"].get("target", {}).get("compute_capability")
            != target_contract["compute_capability"]
        ):
            raise ValueError(f"PI0.5 {backend} TRT/model CUDA target differs")
        if (
            cuda_target == "sm_90"
            and plan["provenance"].get("target", {}).get("name") != target_contract["name"]
        ):
            raise ValueError(f"PI0.5 {backend} TRT/model GPU product differs")
    physical_text_slots, max_valid_text_tokens = (32, 32) if prefix_tokens == 544 else (200, 200)
    text_geometry = {
        "input_text_slots": 200,
        "physical_text_slots": physical_text_slots,
        "max_valid_text_tokens": max_valid_text_tokens,
        "prefix_tokens": prefix_tokens,
        "oversize_behavior": "reject",
    }
    expected = {}
    sources = {}
    for folder, name in [
        (model_native, "libpi05-model-libtorch.so"),
        (tokenizer_native, "libpi05-tokenizer.so"),
        (jpeg_native, "libpi05-jpeg.so"),
    ]:
        entry = json.loads((folder / "build-manifest.json").read_text())
        if entry["library_sha256"] != sha256(folder / name):
            raise ValueError(f"Native build record mismatch: {name}")
        sources[name] = folder / name
        expected[name] = record(folder / name)
    for name, digest in model["stage_library_sha256"].items():
        source = candidate / "native" / name
        if sha256(source) != digest:
            raise ValueError(f"Model stage byte mismatch: {name}")
        sources[name] = source
        expected[name] = record(source)

    out = out.absolute()
    if bundle_providers:
        if provider_source_dir is None or provider_license_dir is None:
            raise ValueError(
                "--bundle-providers requires --provider-source-dir and --provider-license-dir"
            )
        provider_source_dir = provider_source_dir.resolve(strict=True)
        provider_license_dir = provider_license_dir.resolve(strict=True)
        if (
            not provider_source_dir.is_dir()
            or not provider_license_dir.is_dir()
            or not any(path.is_file() for path in provider_license_dir.rglob("*"))
        ):
            raise ValueError("Portable PI0.5 providers require flat libraries and licenses")
    elif provider_source_dir is not None or provider_license_dir is not None:
        raise ValueError("Provider source/license directories require --bundle-providers")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-execution-", dir=out.parent) as temporary:
        work = Path(temporary)

        def copy(source: Path, relative: str, *, hardlink: bool = False) -> None:
            dest = work / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Model assets are immutable; an explicitly local hardlink avoids
            # another 6.7 GB copy. Runtime executables/libraries are independent.
            if hardlink:
                try:
                    os.link(source, dest)
                    return
                except OSError:
                    pass
            shutil.copy2(source, dest)

        for name in manifest["files"]:
            if name.startswith(("model/", "vision/", "evidence/")):
                copy(candidate / name, name, hardlink=True)
        copy(candidate / "manifest.json", "provenance/candidate-manifest.json")
        copy(candidate / "native/build-manifest.json", "provenance/stage-build.json")
        for folder, name in [
            (model_native, "model"),
            (tokenizer_native, "tokenizer"),
            (jpeg_native, "jpeg"),
        ]:
            copy(folder / "build-manifest.json", f"provenance/{name}-build.json")
            for license in folder.glob("*LICENSE*"):
                copy(license, f"licenses/{name}/{license.name}")
            for license in folder.glob("README.ijg"):
                copy(license, f"licenses/{name}/{license.name}")
        if manifest.get("model_variant") == "snapflow1":
            # Preserve the independently pinned Python canonical checkpoint
            # identity as the runtime file bytes. Rust hashes these bytes
            # before parsing, avoiding cross-language float rendering rules.
            (work / "provenance/student-checkpoint.json").write_text(
                json.dumps(
                    manifest["checkpoint_manifest"],
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            (work / "provenance/student-verification.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "sampling": manifest["sampling"],
                        "source_weights_record": manifest["source_weights_record"],
                        "checkpoint_manifest_record": manifest["checkpoint_manifest_record"],
                        "target_time": manifest["target_time"],
                        "dtype_counts": manifest["dtype_counts"],
                        "frozen_prefix_proof": manifest["frozen_prefix_proof"],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        for name, source in sources.items():
            copy(source, f"runtime/lib/{name}")
        copy(executable, "runtime/bin/dexinf")
        if rust_build_record is not None:
            rust_build = json.loads(rust_build_record.read_text())
            for name in ("dexinf",):
                if rust_build["binary_sha256"][name] != sha256(work / "runtime/bin" / name):
                    raise ValueError(f"Rust build record mismatch: {name}")
            copy(rust_build_record, "provenance/rust-build.json")

        thor = None
        if thor_mixed:
            copy(thor_vision_helper, "runtime/lib/libpi05-vision-trt.so")
            # Preserve the basename used by /proc/self/maps. Rust preloads
            # this verified provider before dlopening the helper.
            provider_role = "runtime/lib/" + thor_provider.name
            copy(thor_provider, provider_role, hardlink=True)
            copy(
                thor_vision_helper.with_name("build-manifest.json"),
                "provenance/thor-helper-build.json",
            )
            copy(candidate / "native/quantization.json", "model/quantization.json")
            thor = {
                "helper": "runtime/lib/libpi05-vision-trt.so",
                "provider": provider_role,
                "engine": "vision/pi05-vision.engine",
                "vision_build": "vision/build.json",
                "calibration": "model/quantization.json",
                "helper_build": "provenance/thor-helper-build.json",
            }
        accelerators = {}
        if trt_plans:
            first = next(iter(trt_plans.values()))
            helper = Path(first["assets"]["helper"]["path"])
            provider = Path(first["assets"]["provider"]["path"])
            copy(helper, "runtime/lib/libpi05-vision-trt.so")
            copy(provider, "runtime/lib/libnvinfer.so.10", hardlink=True)
            expected["libpi05-vision-trt.so"] = record(helper)
            expected["libnvinfer.so.10"] = record(provider)
            for backend, plan in trt_plans.items():
                provenance = work / f"provenance/{backend}-trt.json"
                provenance.parent.mkdir(parents=True, exist_ok=True)
                provenance.write_text(
                    json.dumps(plan["provenance"], indent=2, sort_keys=True) + "\n"
                )
                evidence_role = f"evidence/{backend}-trt.json"
                copy(Path(plan["assets"]["evidence"]["path"]), evidence_role)
                if backend == "vision":
                    engine_role = "trt/vision/pi05-vision-fp16-b2.engine"
                    copy(Path(plan["assets"]["engine"]["path"]), engine_role, hardlink=True)
                    accelerators["vision_trt"] = {
                        "helper": "runtime/lib/libpi05-vision-trt.so",
                        "engine": engine_role,
                        "provider": "runtime/lib/libnvinfer.so.10",
                        "provenance": "provenance/vision-trt.json",
                        "prefix_tokens": plan["provenance"]["prefix_tokens"],
                    }
                else:
                    engine_roles = []
                    for name, item in sorted(plan["assets"]["engines"].items()):
                        role = f"trt/prefix/{name}"
                        copy(Path(item["path"]), role, hardlink=True)
                        engine_roles.append(role)
                    copy(
                        Path(plan["assets"]["calibration"]["path"]),
                        "evidence/prefix-trt-calibration.bin",
                        hardlink=True,
                    )
                    copy(
                        Path(plan["assets"]["validation"]["path"]),
                        "evidence/prefix-trt-validation.json",
                        hardlink=True,
                    )
                    accelerators["prefix_trt"] = {
                        "helper": "runtime/lib/libpi05-vision-trt.so",
                        "engines": engine_roles,
                        "provider": "runtime/lib/libnvinfer.so.10",
                        "provenance": "provenance/prefix-trt.json",
                        "prefix_tokens": plan["provenance"]["prefix_tokens"],
                        "layer_mask": plan["provenance"]["layer_mask"],
                    }

        libraries = {}
        paths = {}
        mapped = linked(work / "runtime/bin/dexinf")
        for key, value in mapped.items():
            entry = record(value)
            if key.startswith("libpi05-"):
                if expected.get(key) != entry or value != (work / "runtime/lib" / key).resolve():
                    raise ValueError(f"Binary does not resolve bundled PI0.5 library: {key}")
            libraries[key], paths[key] = entry, str(value).replace(str(work), "<bundle>")
        if any(libraries.get(key) != value for key, value in expected.items()):
            missing = {key for key, value in expected.items() if libraries.get(key) != value}
            # Optional TRT helpers are loaded after model creation rather than
            # linked into the Rust executable, so bind their exact copied bytes here.
            if trt_plans and missing == {"libpi05-vision-trt.so", "libnvinfer.so.10"}:
                for name in sorted(missing):
                    libraries[name] = expected[name]
                    paths[name] = f"<bundle>/runtime/lib/{name}"
            else:
                raise ValueError(
                    f"Binary is not linked to all required PI0.5 libraries: {sorted(missing)}"
                )
        if thor is not None:
            helper = work / thor["helper"]
            closure = {helper.name: helper, **linked(helper)}
            for name, path in closure.items():
                value = record(path)
                if name in libraries and libraries[name] != value:
                    raise ValueError(f"Thor helper resolves a different numerical provider: {name}")
                libraries[name] = value
                paths[name] = str(path).replace(str(work), "<bundle>")
        # CUDA 12.6 NVRTC dlopens its matching builtins during first model
        # warmup. It is absent from DT_NEEDED but is part of the pinned compiler
        # provider. Bind the installed sibling explicitly, never trust a new
        # mapping automatically at runtime.
        if nvrtc_lib_dir is None and cuda_target == "sm_110":
            from torch.utils.cpp_extension import CUDA_HOME

            nvrtc_lib_dir = Path(CUDA_HOME) / "lib64"
        nvrtc_lib_dir = (
            nvrtc_lib_dir or Path(paths["libtorch_cuda.so"]).parents[2] / "nvidia/cuda_nvrtc/lib"
        )
        lazy_nvrtc = {}
        for pattern in ("libnvrtc.so*", "libnvrtc-builtins.so*"):
            providers = {path.resolve(strict=True) for path in nvrtc_lib_dir.glob(pattern)}
            if len(providers) != 1:
                raise ValueError(f"Expected one matching {pattern} provider; set --nvrtc-lib-dir")
            provider = providers.pop()
            if provider.name not in libraries:
                lazy_nvrtc[provider.name] = record(provider)
            paths[provider.name] = str(provider)
        # cuDNN's installed plugin inventory is fixed before execution. Which
        # components it maps is lazy; verify every mapped component, without
        # requiring the model to load unused engines merely for validation.
        cudnn = [Path(value) for key, value in paths.items() if key.startswith("libcudnn.so")]
        if len(cudnn) != 1:
            raise ValueError("Expected one installed cuDNN provider")
        optional = {
            path.name: record(path)
            for path in sorted(
                {path.resolve(strict=True) for path in cudnn[0].parent.glob("libcudnn_*.so*")}
            )
        }
        optional.update(lazy_nvrtc)
        if bundle_providers:
            runtime_lib = work / "runtime/lib"
            provider_sources = {
                **{
                    name: Path(path).resolve(strict=True)
                    for name, path in mapped.items()
                    if not Path(path).resolve(strict=True).is_relative_to(work)
                },
                **{
                    name: path.resolve(strict=True)
                    for name, path in (
                        (path.name, path) for path in cudnn[0].parent.glob("libcudnn_*.so*")
                    )
                },
                **{name: Path(paths[name]).resolve(strict=True) for name in lazy_nvrtc},
            }
            support = {
                name: provider_source_dir / name for name in ("libcupti.so.12", "libcufile.so.0")
            }
            if not all(path.is_file() and not path.is_symlink() for path in support.values()):
                raise ValueError("Portable PI0.5 closure lacks regular CUPTI/cuFile providers")
            provider_sources.update(support)
            observed_providers = {
                path.name for path in provider_source_dir.iterdir() if path.is_file()
            }
            if any(
                path.is_symlink() for path in provider_source_dir.iterdir()
            ) or observed_providers != set(provider_sources):
                raise ValueError("Portable PI0.5 provider directory differs from resolved closure")
            if any(
                not source.is_relative_to(provider_source_dir)
                for source in provider_sources.values()
            ):
                raise ValueError("Portable PI0.5 provider resolved outside supplied closure")
            for name, source in sorted(provider_sources.items()):
                destination = runtime_lib / name
                if destination.exists():
                    if record(destination) != record(source):
                        raise ValueError(f"Bundled provider name collision: {name}")
                else:
                    copy(source, f"runtime/lib/{name}")
            for source in sorted(provider_license_dir.rglob("*")):
                if source.is_symlink():
                    raise ValueError(f"Provider license tree contains a symlink: {source}")
                if source.is_file():
                    copy(
                        source,
                        "licenses/providers/" + source.relative_to(provider_license_dir).as_posix(),
                    )

            portable = linked(work / "runtime/bin/dexinf", runtime_lib)
            for name, path in portable.items():
                if not path.is_relative_to(runtime_lib):
                    raise ValueError(f"Portable PI0.5 provider escaped bundle: {name} => {path}")
            if trt_plans:
                helper_mapped = linked(runtime_lib / "libpi05-vision-trt.so", runtime_lib)
                for name, path in helper_mapped.items():
                    if not path.is_relative_to(runtime_lib):
                        raise ValueError(
                            f"Portable PI0.5 TRT provider escaped bundle: {name} => {path}"
                        )
            libraries = {name: record(path) for name, path in portable.items()}
            paths = {name: f"<bundle>/runtime/lib/{path.name}" for name, path in portable.items()}
            for name, value in expected.items():
                if libraries.get(name) != value:
                    # TRT helper/provider are dlopened and remain explicitly
                    # bound even though they do not occur in executable ldd.
                    if trt_plans and name in {"libpi05-vision-trt.so", "libnvinfer.so.10"}:
                        libraries[name] = value
                        paths[name] = f"<bundle>/runtime/lib/{name}"
                    else:
                        raise ValueError(f"Portable binary lost required PI0.5 library: {name}")
            lazy_nvrtc = {name: record(runtime_lib / name) for name in lazy_nvrtc}
            optional = {name: record(runtime_lib / name) for name in optional}
            paths.update({name: f"<bundle>/runtime/lib/{name}" for name in lazy_nvrtc})
        (work / "runtime/pi05-libraries.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "libraries": libraries,
                    "optional_libraries": optional,
                    "build_resolved_paths": paths,
                    "scope": (
                        "Bundled numerical DT_NEEDED providers, NVRTC and cuDNN plugin inventory; startup rejects unrecorded numerical mappings after warmup. Linux ABI, OS and GPU driver remain platform dependencies."
                        if bundle_providers
                        else "Numerical DT_NEEDED providers, NVRTC and installed cuDNN plugin inventory; startup rejects unrecorded numerical mappings after warmup. OS and GPU driver remain platform dependencies."
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        files = {
            str(path.relative_to(work)): record(path)
            for path in sorted(work.rglob("*"))
            if path.is_file()
        }
        plan = "thor_fp8_device_kv_full_graph" if thor_mixed else "bf16_device_kv_full_graph"
        if "vision" in trt_plans:
            plan += "_vision_fp16_trt"
        if "prefix" in trt_plans:
            plan += "_prefix_fp8_trt"
        result = {
            "schema_version": 2,
            "kind": "execution_bundle",
            "family": "pi05",
            "model_id": "pi05-libero",
            "variant": variant,
            "plan": plan,
            "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "target": {
                "name": target_contract["name"],
                "compute_capability": target_contract["compute_capability"],
            },
            "source": {
                "model_sha256": manifest["source_model_sha256"],
                "candidate_content_sha256": manifest["content_sha256"],
                "effective_weight_sha256": manifest["effective_weight_sha256"],
                **(
                    {"frozen_prefix_proof": manifest["frozen_prefix_proof"]}
                    if manifest.get("model_variant") == "snapflow1"
                    else {}
                ),
            },
            "runtime": {
                "executable": "runtime/bin/dexinf",
                "pi05": {
                    "weights": "model/weights.safetensors",
                    "vision": "vision/pi05-vision.ts",
                    "tokenizer": "model/paligemma_tokenizer.model",
                    "norm_stats": "model/norm_stats.json",
                    "native_library_manifest": "runtime/pi05-libraries.json",
                    "text_geometry": text_geometry,
                    **({"thor": thor} if thor is not None else {}),
                    **({"sampling": sampling} if sampling is not None else {}),
                    **(
                        {
                            "checkpoint_manifest": "provenance/student-checkpoint.json",
                            "student_verification": "provenance/student-verification.json",
                        }
                        if variant == "snapflow1"
                        else {}
                    ),
                    **({"accelerators": accelerators} if accelerators else {}),
                },
            },
            "files": files,
            "builder_sha256": sha256(Path(__file__).resolve()),
            "quality_claim": False,
            "fixed_input_parity_claim": False,
        }
        (work / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        from dexinf.models.pi05.manifest import validate_execution_target
        from dexinf.models.pi05.thor_runtime import validate as validate_thor

        validate_execution_target(work, result)
        validate_thor(work, result)
        os.rename(work, out)
    return {
        "path": str(out),
        "manifest_sha256": sha256(out / "manifest.json"),
        "files": len(files),
        "numerical_libraries": len(libraries),
        "candidate": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "candidate",
        "model-native",
        "tokenizer-native",
        "jpeg-native",
        "executable",
        "out",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--nvrtc-lib-dir", type=Path)
    parser.add_argument("--thor-vision-helper", type=Path)
    parser.add_argument("--rust-build-record", type=Path)
    parser.add_argument("--vision-trt-plan", type=Path)
    parser.add_argument("--prefix-trt-plan", type=Path)
    parser.add_argument(
        "--sampling-mode",
        choices=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps", "snapflow1"),
    )
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--bundle-providers", action="store_true")
    parser.add_argument("--provider-source-dir", type=Path)
    parser.add_argument("--provider-license-dir", type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
