"""Native build orchestration tests; no compiler/GPU/model execution."""

import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def aot_builders(monkeypatch):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget

    root = Path(__file__).resolve().parents[2]
    from dexinf.build.native_build import aot as baseline, thor_aot as thor

    state = SimpleNamespace(
        baseline=baseline,
        thor=thor,
        profiles=root / "runtime/kernels/dm05/profiles",
        target=GPUTarget("cuda", 110, 32),
        compiled=[],
        commands=[],
    )
    monkeypatch.setattr(
        triton.runtime,
        "driver",
        SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: state.target)),
    )
    monkeypatch.setattr(triton.knobs.runtime, "override_arch", None)

    def compile_kernel(spec, *args):
        state.compiled.append(spec)
        return {
            **asdict(spec),
            "generated_header": f"{spec.output_name}_linked.h",
            "generated_source": f"{spec.output_name}_linked.c",
        }

    monkeypatch.setattr(baseline, "compile_spec", compile_kernel)
    monkeypatch.setattr(thor, "compile_spec", compile_kernel)
    monkeypatch.setattr(
        baseline.subprocess,
        "run",
        lambda args, **kwargs: state.commands.append(args),
    )
    return state


@pytest.mark.parametrize(
    "backend,arch,warp_size,profile,override",
    [
        ("cuda", 89, 32, "nvidia-thor-native.json", None),
        ("cuda", 110, 32, "nvidia-rtx4090d.json", None),
        ("hip", 110, 32, "nvidia-thor-native.json", None),
        ("cuda", 110, 64, "nvidia-thor-native.json", None),
        ("cuda", 110, 32, "nvidia-thor-native.json", "sm89"),
    ],
)
def test_aot_target_mismatch_preserves_output(
    tmp_path,
    monkeypatch,
    aot_builders,
    backend,
    arch,
    warp_size,
    profile,
    override,
):
    import triton
    from triton.backends.compiler import GPUTarget

    aot_builders.target = GPUTarget(backend, arch, warp_size)
    monkeypatch.setattr(triton.knobs.runtime, "override_arch", override)
    output = tmp_path / "aot"
    output.mkdir()
    sentinel = output / "manifest.json"
    sentinel.write_bytes(b"previous bundle")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dexinf.build.native_build.aot",
            "--profile",
            str(aot_builders.profiles / profile),
            "--output-dir",
            str(output),
            "--buckets",
            "576",
        ],
    )

    with pytest.raises(ValueError, match="AOT target mismatch"):
        aot_builders.baseline.main()

    assert sentinel.read_bytes() == b"previous bundle"
    assert list(output.iterdir()) == [sentinel]
    assert not aot_builders.compiled
    assert not aot_builders.commands


@pytest.mark.parametrize(
    "arch,profile",
    [
        (89, "nvidia-rtx4090d.json"),
        (110, "nvidia-thor-native.json"),
    ],
)
def test_aot_manifest_records_verified_compile_target(
    tmp_path,
    monkeypatch,
    aot_builders,
    arch,
    profile,
):
    from triton.backends.compiler import GPUTarget

    aot_builders.target = GPUTarget("cuda", arch, 32)
    output = tmp_path / "aot"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dexinf.build.native_build.aot",
            "--profile",
            str(aot_builders.profiles / profile),
            "--output-dir",
            str(output),
            "--buckets",
            "576",
        ],
    )
    aot_builders.baseline.main()

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["target"]["cuda_capability"] == [arch // 10, arch % 10]
    assert manifest["compile_target"] == {"backend": "cuda", "arch": arch, "warp_size": 32}
    assert len(aot_builders.compiled) == len(manifest["shared"]) + len(manifest["buckets"]["576"])
    assert aot_builders.compiled


def _thor_aot_args(tmp_path, monkeypatch, compile_target):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    manifest = {
        "target": {"cuda_capability": [11, 0]},
        "buckets": {str(bucket): [] for bucket in (576, 704, 768, 896, 1024)},
    }
    if compile_target is not None:
        manifest["compile_target"] = compile_target
    (baseline / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "thor"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dexinf.build.native_build.thor_aot",
            "--baseline-dir",
            str(baseline),
            "--output-dir",
            str(output),
        ],
    )
    return output


@pytest.mark.parametrize(
    "compile_target",
    [
        None,
        {"backend": "cuda", "arch": 89, "warp_size": 32},
        {"backend": "hip", "arch": 110, "warp_size": 32},
        {"backend": "cuda", "arch": 110, "warp_size": 64},
    ],
)
def test_thor_aot_rejects_unverified_baseline(
    tmp_path,
    monkeypatch,
    aot_builders,
    compile_target,
):
    output = _thor_aot_args(tmp_path, monkeypatch, compile_target)
    with pytest.raises(ValueError, match=r"rebuild.*dexinf\.build\.native_build\.aot"):
        aot_builders.thor.main()
    assert not output.exists()
    assert not aot_builders.compiled
    assert not aot_builders.commands


def test_thor_aot_rejects_wrong_gpu_before_creating_output(tmp_path, monkeypatch, aot_builders):
    from triton.backends.compiler import GPUTarget

    aot_builders.target = GPUTarget("cuda", 89, 32)
    output = _thor_aot_args(
        tmp_path,
        monkeypatch,
        {"backend": "cuda", "arch": 110, "warp_size": 32},
    )
    with pytest.raises(ValueError, match="expected cuda:110:32.*cuda:89:32"):
        aot_builders.thor.main()
    assert not output.exists()
    assert not aot_builders.compiled
    assert not aot_builders.commands


def test_thor_aot_manifest_records_verified_compile_target(tmp_path, monkeypatch, aot_builders):
    target = {"backend": "cuda", "arch": 110, "warp_size": 32}
    output = _thor_aot_args(tmp_path, monkeypatch, target)
    aot_builders.thor.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["compile_target"] == target
    assert manifest["compiled_specializations"] == len(aot_builders.compiled)
    assert aot_builders.compiled


def test_thor_bf16_multibucket_profile_preserves_promoted_b576_specs(monkeypatch):
    pytest.importorskip("triton")
    root = Path(__file__).resolve().parents[2]
    from dexinf.build.native_build import aot as build
    from dexinf.build.native_build.kernel_profiles import load_device_kernel_profile

    profiles = root / "runtime/kernels/dm05/profiles"
    profile = load_device_kernel_profile(profiles / "nvidia-thor-bf16.json")
    promoted = load_device_kernel_profile(profiles / "nvidia-thor-b576.json")
    baseline = load_device_kernel_profile(profiles / "nvidia-thor-native.json")
    assert profile.buckets == (576, 704, 768, 896, 1024)
    assert build.shared_specs(profile, 576) == build.shared_specs(promoted, 576)
    assert build.bucket_specs(profile, 576) == build.bucket_specs(promoted, 576)
    for bucket in (704, 768, 896, 1024):
        assert build.bucket_specs(profile, bucket) == build.bucket_specs(baseline, bucket)


@pytest.mark.parametrize(
    "plan,target,arch,chunk",
    [
        ("bf16_mixed", "nvidia/rtx4090d", "89", 10),
        ("bf16_mixed", "nvidia/thor", "110", 10),
        ("thor_fp8", "nvidia/thor", "110", 10),
        ("thor_fp8", "nvidia/thor", "110", 50),
    ],
)
def test_native_precision_build_dispatch(tmp_path, monkeypatch, plan, target, arch, chunk):
    root = Path(__file__).resolve().parents[2]
    module = importlib.import_module("dexinf.build.native_build.runtime")
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"chunk_size": chunk, "action_dim": 32}))
    for name in ("model.safetensors", "norm_stats.json", "tokenizer.json"):
        (source / name).write_bytes(b"fixture")
    vision = tmp_path / "vision.engine"
    vision.write_bytes(b"engine")
    quant = tmp_path / "quant.pack"
    quant.write_bytes(b"quantized")
    proof = {
        "format": "dm05_thor_fp8",
        "version": 1,
        "weight_profile_id": "dm05-thor-quantized-weights-v1",
        "suffix_length": chunk,
        "cuda_capability": [11, 0],
        "source_model_sha256": module._sha256(source / "model.safetensors"),
        "source_config_sha256": module._sha256(source / "config.json"),
        "pack_sha256": module._sha256(quant),
        "pack_bytes": quant.stat().st_size,
    }
    quant.with_suffix(".pack.json").write_text(json.dumps(proof))
    for key in ("CUDA_ROOT", "TENSORRT_ROOT", "TENSORRT_LIBRARY_DIR"):
        monkeypatch.setenv(key, "/test-toolkit")
    # Stale environment settings cannot silently select the wrong target.
    monkeypatch.setenv("DEXINF_CUDA_ARCH", "89" if arch == "110" else "110")
    monkeypatch.setenv("DEXINF_NATIVE_PREBUILT_DIR", "/wrong-target")
    monkeypatch.setenv("DEXINF_DM05_AOT_ROOT", "/wrong-aot")
    monkeypatch.delenv("FLASHRT_ROOT", raising=False)
    if plan == "thor_fp8":
        monkeypatch.setenv("FLASHRT_ROOT", "/flashrt")
    commands = []

    def command(args, **kwargs):
        commands.append(args)
        if args[0] == "cargo":
            env = kwargs["env"]
            assert env["DEXINF_CUDA_ARCH"] == arch
            assert env["DEXINF_ENABLE_THOR_FP8"] == ("ON" if plan == "thor_fp8" else "OFF")
            assert "DEXINF_NATIVE_PREBUILT_DIR" not in env
            if arch == "110":
                assert env["CPATH"].split(":")[0] == "/test-toolkit/include"
                assert env["DEXINF_ROBOTWIN_AOT_ROOT"].endswith(".aot-robotwin")
                assert env["DEXINF_ROBOTWIN_SNAPFLOW_AOT_ROOT"].endswith(".aot-robotwin-snapflow")
            output = Path(env["CARGO_TARGET_DIR"]) / "release"
            output.mkdir(parents=True)
            (output / "dexinf").write_bytes(b"fixture binary")
        elif "pack-weights" in args:
            assert "--prefix-mlp-bf16" not in args
            output = Path(args[args.index("--out") + 1])
            output.write_bytes(b"packed")
            output.with_suffix(".json").write_text(
                json.dumps({"source_model_sha256": proof["source_model_sha256"]})
            )

    monkeypatch.setattr(module.subprocess, "run", command)
    build_source = (
        source
        if chunk == 10
        else SimpleNamespace(
            path=source,
            definition={
                "model_id": "dm05-robotwin2",
                "cameras": ["images_1", "images_2", "images_3"],
                "action_dim": 14,
                "add_state": True,
            },
        )
    )
    record = module.build_native(
        build_source,
        plan=plan,
        target={"name": target},
        out=tmp_path / "built",
        vision_engine=vision,
        thor_quantized_weights=quant if plan == "thor_fp8" else None,
    )
    assert record["status"] == "candidate"
    assert "prefix_mlp_backend" not in record["runtime_config"]
    assert record["runtime_config"].get("thorFP8", False) == (plan == "thor_fp8")
    assert record["runtime_config"]["chunk_size"] == chunk
    if chunk == 50:
        assert record["runtime_config"]["prefix_buckets"] == [896, 1024]
        assert len(record["runtime_config"]["image_keys"]) == 3
    aot_commands = [args for args in commands if "--profile" in args]
    assert len(aot_commands) == (1 if arch == "110" else 0)
    if arch == "110":
        assert Path(aot_commands[0][aot_commands[0].index("--profile") + 1]).name == (
            "nvidia-thor-bf16.json" if plan == "bf16_mixed" else "nvidia-thor-native.json"
        )
    assert sum("dexinf.build.native_build.thor_aot" in args for args in commands) == (
        plan == "thor_fp8"
    )
    assert all("tools/scripts" not in " ".join(args) for args in commands)
    assert ("runtime/thorFP8.dm05w" in record["artifacts"]) == (plan == "thor_fp8")


@pytest.mark.parametrize(
    "plan,target",
    [
        ("bf16_mixed", "nvidia/rtx4090d"),
        ("thor_fp8", "nvidia/thor"),
    ],
)
def test_public_student_staging_preserves_original_config_and_manifest(
    tmp_path, monkeypatch, plan, target
):
    root = Path(__file__).resolve().parents[2]
    module = importlib.import_module("dexinf.build.native_build.runtime")
    source = tmp_path / "source"
    source.mkdir()
    # Intentional formatting must survive; effective config has extra metadata.
    raw_config = b'{ "chunk_size": 50, "sampling_mode": "snapflow1" }\n'
    (source / "config.json").write_bytes(raw_config)
    for name in ["model.safetensors", "norm_stats.json", "tokenizer.json"]:
        (source / name).write_bytes(name.encode())
    definition = {
        "model_id": "dm05-robotwin2",
        "cameras": ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"],
        "action_dim": 14,
        "add_state": True,
    }
    manifest = {
        "kind": "model_package",
        "variant": "snapflow1",
        "definition": definition,
        "files": {
            name: {}
            for name in ["config.json", "model.safetensors", "norm_stats.json", "tokenizer.json"]
        },
    }
    manifest_bytes = json.dumps(manifest, indent=3).encode() + b"\n"
    (source / "manifest.json").write_bytes(manifest_bytes)
    vision = tmp_path / "vision.engine"
    vision.write_bytes(b"vision")
    identity = {
        "files": {"model.safetensors": {"sha256": module._sha256(source / "model.safetensors")}}
    }
    resolved = SimpleNamespace(
        path=source,
        definition=definition,
        identity=identity,
        effective_config={**json.loads(raw_config), "dexinfer": definition},
    )
    for key in ["CUDA_ROOT", "TENSORRT_ROOT", "TENSORRT_LIBRARY_DIR"]:
        monkeypatch.setenv(key, "/test-toolkit")
    quant = None
    if plan == "thor_fp8":
        monkeypatch.setenv("FLASHRT_ROOT", "/flashrt")
        quant = tmp_path / "student.pack"
        quant.write_bytes(b"student quantized")
        quant.with_suffix(".pack.json").write_text(
            json.dumps(
                {
                    "format": "dm05_thor_fp8",
                    "version": 1,
                    "weight_profile_id": "dm05-thor-quantized-weights-v1",
                    "suffix_length": 50,
                    "cuda_capability": [11, 0],
                    "source_model_sha256": module._sha256(source / "model.safetensors"),
                    "source_config_sha256": module._sha256(source / "config.json"),
                    "pack_sha256": module._sha256(quant),
                    "pack_bytes": quant.stat().st_size,
                }
            )
        )

    def command(args, **kwargs):
        if args[0] == "cargo":
            output = Path(kwargs["env"]["CARGO_TARGET_DIR"]) / "release"
            output.mkdir(parents=True)
            for binary in ["dexinf"]:
                (output / binary).write_bytes(b"test binary")
        elif "pack-weights" in args:
            assert "--prefix-mlp-bf16" not in args
            assert args[args.index("--model") + 1] == str(source)
            pack = Path(args[args.index("--out") + 1])
            pack.write_bytes(b"test pack")
            pack.with_suffix(".json").write_text(
                json.dumps(
                    {"source_model_sha256": identity["files"]["model.safetensors"]["sha256"]}
                )
            )

    monkeypatch.setattr(module.subprocess, "run", command)
    out = tmp_path / "built"
    record = module.build_native(
        resolved,
        plan=plan,
        target={"name": target},
        out=out,
        vision_engine=vision,
        thor_quantized_weights=quant,
    )
    assert record["status"] == "candidate"
    assert record["checkpoint_manifest"] == "runtime/model/manifest.json"
    assert record["runtime_config"]["diffusion_steps"] == 1
    assert record["runtime_config"]["chunk_size"] == 50
    assert (out / "runtime/model/config.json").read_bytes() == raw_config
    assert (out / "runtime/model/manifest.json").read_bytes() == manifest_bytes
    assert not (out / "runtime/model/model.safetensors").exists()
