#!/usr/bin/env python3
"""Compile native binaries and pack exact source weights without running inference.

The caller assembles the returned files plus verified engine components into an
ExecutionBundle. Effective model config is staged; source checkpoints are never
rewritten. Runtime validation and parity remain separate required steps.
"""

from __future__ import annotations
import argparse
from datetime import datetime
from dexinf.artifacts import hash_file as _sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo


def build_native(
    source, *, plan, target, out, vision_engine, thor_quantized_weights=None, python_executable=None
):
    source_path = Path(getattr(source, "path", source)).resolve()
    out = Path(out).resolve()
    target_name = target.get("name") if isinstance(target, dict) else target
    thor = target_name == "nvidia/thor"
    if plan not in ("bf16_mixed", "thor_fp8"):
        raise ValueError("Unknown native build plan; expected bf16_mixed or thor_fp8")
    if plan == "thor_fp8" and not thor:
        raise ValueError("thor_fp8 requires nvidia/thor")
    if thor_quantized_weights is not None and plan != "thor_fp8":
        raise ValueError("thor_quantized_weights requires thor_fp8")
    out.mkdir(parents=True, exist_ok=True)
    definition = getattr(source, "definition", {})
    identity = getattr(source, "identity", {})
    raw_config = json.loads((source_path / "config.json").read_text())
    config = dict(getattr(source, "effective_config", None) or raw_config)
    public_package = (source_path / "manifest.json").is_file() and config.get(
        "sampling_mode"
    ) == "snapflow1"
    package = json.loads((source_path / "manifest.json").read_text()) if public_package else None
    if public_package:
        if package.get("kind") != "model_package" or package.get("variant") != "snapflow1":
            raise ValueError("Expected a SnapFlow model_package")
        if definition and definition != package["definition"]:
            raise ValueError("Resolved student definition differs from package")
        definition = package["definition"]
        # Preserve original model bytes; effective config only adds semantic definition.
        config = raw_config
    record = {
        "status": "planned",
        "backend": "dm05_native",
        "plan": plan,
        "target": target,
        "artifacts": {},
        "pending": [],
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
    }
    if target_name not in ("nvidia/rtx4090d", "nvidia/thor"):
        record["pending"].append("target_native_kernels_not_implemented")
    robotwin = definition.get("model_id") == "dm05-robotwin2"
    if plan == "thor_fp8":
        if thor_quantized_weights is None:
            record["pending"].append("thor_quantized_weights_required")
        else:
            from dexinf.artifacts import verify_thor_quantized_weights

            quantized = Path(thor_quantized_weights).absolute()
            quantized_proof = quantized.with_suffix(quantized.suffix + ".json")
            verify_thor_quantized_weights(
                quantized,
                quantized_proof,
                source_sha256=_sha256(source_path / "model.safetensors"),
                config_path=source_path / "config.json",
                suffix_length=config["chunk_size"],
            )
    if (
        definition.get("chunk_size") is not None
        and config.get("chunk_size") != definition["chunk_size"]
    ):
        record["pending"].append("effective_chunk_differs_from_native_profile")
    if definition.get("model_id") not in (None, "dm05-libero", "dm05-robotwin2"):
        record["pending"].append("public_profile_native_adapter_not_implemented")
    if config.get("sampling_mode") == "snapflow1" and config != raw_config:
        record["pending"].append("snapflow_manifest_requires_unmodified_export_config")
    if not vision_engine or not Path(vision_engine).is_file():
        record["pending"].append("vision_engine_required")
    for variable in ("CUDA_ROOT", "TENSORRT_ROOT", "TENSORRT_LIBRARY_DIR"):
        if not os.environ.get(variable):
            record["pending"].append(f"environment:{variable}")
    if plan == "thor_fp8" and not os.environ.get("FLASHRT_ROOT"):
        record["pending"].append("environment:FLASHRT_ROOT")
    if record["pending"]:
        return record
    repo = Path(__file__).resolve().parents[3]
    target_dir = out / ".native-build"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    # Child builds must load the selected checkout, including from a wheel.
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    # Managed builds select architecture/precision from the requested plan,
    # never from a different target's ambient AOT or prebuilt-library override.
    for name in (
        "DEXINF_NATIVE_PREBUILT_DIR",
        "DEXINF_DM05_AOT_ROOT",
        "DEXINF_THOR_AOT_ROOT",
        "DEXINF_ROBOTWIN_AOT_ROOT",
        "DEXINF_ROBOTWIN_SNAPFLOW_AOT_ROOT",
    ):
        env.pop(name, None)
    env["DEXINF_CUDA_ARCH"] = "110" if thor else "89"
    env["DEXINF_ENABLE_THOR_FP8"] = "ON" if plan == "thor_fp8" else "OFF"
    record["cuda_arch"] = env["DEXINF_CUDA_ARCH"]
    if thor:
        kernels = repo / "runtime/kernels/dm05"
        profile = (
            kernels
            / "profiles"
            / ("nvidia-thor-bf16.json" if plan == "bf16_mixed" else "nvidia-thor-native.json")
        )
        aot = out / ".aot-baseline"
        env["PYTHONPATH"] = str(kernels) + os.pathsep + env.get("PYTHONPATH", "")
        ptxas = str(Path(env["CUDA_ROOT"]) / "bin/ptxas")
        env["TRITON_PTXAS_PATH"] = ptxas
        env["TRITON_PTXAS_BLACKWELL_PATH"] = ptxas
        env["CPATH"] = str(Path(env["CUDA_ROOT"]) / "include") + os.pathsep + env.get("CPATH", "")
        subprocess.run(
            [
                str(python_executable or sys.executable),
                "-m",
                "dexinf.build.native_build.aot",
                "--profile",
                str(profile),
                "--output-dir",
                str(aot),
            ],
            cwd=repo,
            env=env,
            check=True,
        )
        env["DEXINF_DM05_AOT_ROOT"] = str(aot)
        record["kernel_profile"] = {"path": str(profile), "sha256": _sha256(profile)}
        for script, directory, variable in (
            ("dexinf.build.native_build.robotwin_aot", ".aot-robotwin", "DEXINF_ROBOTWIN_AOT_ROOT"),
            (
                "dexinf.build.native_build.snapflow_aot",
                ".aot-robotwin-snapflow",
                "DEXINF_ROBOTWIN_SNAPFLOW_AOT_ROOT",
            ),
        ):
            suffix_aot = out / directory
            subprocess.run(
                [
                    str(python_executable or sys.executable),
                    "-m",
                    script,
                    "--output-dir",
                    str(suffix_aot),
                ],
                cwd=repo,
                env=env,
                check=True,
            )
            env[variable] = str(suffix_aot)
        if plan == "thor_fp8":
            thor_aot = out / ".aot-thor-fp8"
            subprocess.run(
                [
                    str(python_executable or sys.executable),
                    "-m",
                    "dexinf.build.native_build.thor_aot",
                    "--baseline-dir",
                    str(aot),
                    "--output-dir",
                    str(thor_aot),
                ],
                cwd=repo,
                env=env,
                check=True,
            )
            env["DEXINF_THOR_AOT_ROOT"] = str(thor_aot)
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "-p",
            "dexinf-runtime",
            "--features",
            "native-runtime",
            "--bin",
            "dexinf",
        ],
        cwd=repo,
        env=env,
        check=True,
    )
    binary_dir = out / "runtime/bin"
    binary_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target_dir / "release/dexinf", binary_dir / "dexinf")
    model_dir = out / "runtime/model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config, sort_keys=True, indent=2) + "\n")
    if plan == "thor_fp8":
        # The quantization proof binds the original config bytes. Runtime shape
        # selection remains explicit in runtime_config below.
        shutil.copy2(source_path / "config.json", model_dir / "config.json")
    metadata_names = ["norm_stats.json", "tokenizer.json"]
    if config.get("sampling_mode") == "snapflow1":
        checkpoint_manifest = package or json.loads(
            (source_path / "dm05_checkpoint_manifest.json").read_text()
        )
        metadata_names += (
            ["manifest.json"] if public_package else ["dm05_checkpoint_manifest.json", "_SUCCESS"]
        )
        metadata_names += [
            name
            for name in checkpoint_manifest["files"]
            if name not in ("model.safetensors", "config.json", *metadata_names)
        ]
        if any(Path(name).name != name for name in metadata_names):
            raise ValueError("Checkpoint metadata must use plain filenames")
        # SnapFlow manifests bind exact original bytes, not reserialized JSON.
        shutil.copy2(source_path / "config.json", model_dir / "config.json")
    for name in metadata_names:
        shutil.copy2(source_path / name, model_dir / name)
    # The temporary source directory can reference immutable source weights;
    # no symlinks are included among the returned deployment files.
    pack_source = out / ".pack-source"
    pack_source.mkdir(exist_ok=True)
    for path in model_dir.iterdir():
        shutil.copy2(path, pack_source / path.name)
    weights_link = pack_source / "model.safetensors"
    if weights_link.is_symlink():
        weights_link.unlink()
    if weights_link.exists():
        raise FileExistsError(f"Unexpected packing source file: {weights_link}")
    weights_link.symlink_to(source_path / "model.safetensors")
    weights = out / "runtime/weights.dm05w"
    try:
        pack_command = [
            str(binary_dir / "dexinf"),
            "pack-weights",
            "--model",
            str(source_path if config.get("sampling_mode") == "snapflow1" else pack_source),
            "--out",
            str(weights),
        ]
        subprocess.run(pack_command, check=True)
    finally:
        weights_link.unlink(missing_ok=True)
    sidecar = json.loads(weights.with_suffix(".json").read_text())
    expected_source = identity.get("files", {}).get("model.safetensors", {}).get("sha256")
    if expected_source is not None and sidecar.get("source_model_sha256") != expected_source:
        raise ValueError("Packed weight source differs from the resolved model identity")
    for path in [
        binary_dir / "dexinf",
        weights,
        weights.with_suffix(".json"),
        *sorted(model_dir.iterdir()),
    ]:
        record["artifacts"][str(path.relative_to(out))] = {
            "path": str(path),
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
    if plan == "thor_fp8":
        for original, name in (
            (quantized, "runtime/thorFP8.dm05w"),
            (quantized_proof, "runtime/thorFP8.json"),
        ):
            path = out / name
            shutil.copy2(original, path)
            record["artifacts"][name] = {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        verify_thor_quantized_weights(
            out / "runtime/thorFP8.dm05w",
            out / "runtime/thorFP8.json",
            source_sha256=sidecar["source_model_sha256"],
            config_path=model_dir / "config.json",
            suffix_length=config["chunk_size"],
        )
        record["weights_verification"] = "runtime/thorFP8.json"
    record["runtime_config"] = {
        "model_dir": "runtime/model",
        "weight_pack": "runtime/weights.dm05w",
        "vision_engine": "components/vision.engine",
        "sampling_mode": config.get("sampling_mode", "legacy_euler"),
        "diffusion_steps": 1
        if config.get("sampling_mode") == "snapflow1"
        else config.get("diffusion_steps", 10),
        "image_keys": definition.get("cameras", ["images_1", "images_2"]),
        "output_action_dim": definition.get("action_dim", 7),
        "chunk_size": config["chunk_size"],
        "prefix_buckets": [896, 1024] if robotwin else [576, 704, 768, 896, 1024],
        "max_prefix_len": 1024,
        "tokenizer_max_length": 1024 if robotwin else 576,
        "add_state": definition.get("add_state", False),
    }
    if plan == "thor_fp8":
        record["runtime_config"].update(thorFP8=True, thor_fp8_weight_pack="runtime/thorFP8.dm05w")
    if public_package:
        record["checkpoint_manifest"] = "runtime/model/manifest.json"
    record["status"] = "candidate"
    record["pending"] = [
        "execution_bundle_assembly",
        "same_target_native_parity",
        "closed_loop_quality",
        "latency",
    ]
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--plan", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--vision-engine", type=Path)
    p.add_argument("--thor-quantized-weights", type=Path)
    p.add_argument("--record", type=Path)
    args = p.parse_args()
    record = build_native(
        args.source,
        plan=args.plan,
        target=args.target,
        out=args.out,
        vision_engine=args.vision_engine,
        thor_quantized_weights=args.thor_quantized_weights,
    )
    destination = args.record or args.out / "native-build-record.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
