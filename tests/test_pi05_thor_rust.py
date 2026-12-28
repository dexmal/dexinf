"""Thor execution admission, calibration identity, and shared build CLI."""

import copy
import json
from pathlib import Path

import pytest

from dexinf.artifacts import ArtifactError, file_record, write_json
from dexinf.models.pi05.thor_runtime import PLAN, validate
from dexinf.models.pi05.manifest import validate_execution_target
from dexinf.models.pi05.candidate_bundle import PROJECTION_LIBRARIES
from dexinf.targets import target_identity
from test_model_dispatch import hopper_bundle


def thor_bundle(root, precision="thor_fp8"):
    manifest = hopper_bundle(root)
    identity = target_identity("nvidia/thor")
    manifest["target"] = {"name": identity.name, "compute_capability": "11.0"}
    stage_path = root / "provenance/stage-build.json"
    stage = json.loads(stage_path.read_text())
    stage.update(
        target="sm_110",
        target_contract=identity.stage_contract(),
        scope="pi05-native-sm110-build-provenance",
        precision=precision,
    )
    for name, row in stage["libraries"].items():
        row["command"] = [
            part.replace("compute_90,code=sm_90", "compute_110,code=sm_110")
            for part in row["command"]
        ]
        row["precision"] = precision if name in PROJECTION_LIBRARIES else "reference"
        row["source_files"] = {row["source"]: row["source_sha256"]}
        row["required_symbols"] = [row["required_symbol"]]
        if name in PROJECTION_LIBRARIES:
            row["required_symbols"].append("pi05_native_precision")

    def put(name, value):
        write_json(root / name, value)
        manifest["files"][name] = file_record(root / name)

    put("provenance/stage-build.json", stage)
    model = json.loads((root / "provenance/model-build.json").read_text())
    model.update(
        target="sm_110",
        target_contract=identity.stage_contract(),
        command=[
            "g++",
            "-DPI05_CUDA_ARCH_MAJOR=11",
            "-DPI05_CUDA_ARCH_MINOR=0",
            '-DPI05_CUDA_PRODUCT="Thor"',
        ],
        stage_build_manifest_sha256=manifest["files"]["provenance/stage-build.json"]["sha256"],
    )
    put("provenance/model-build.json", model)
    pi05 = manifest["runtime"]["pi05"]
    pi05["text_geometry"] = {"prefix_tokens": 968}
    if precision == "bf16":
        return manifest
    manifest["plan"] = PLAN
    manifest["source"]["effective_weight_sha256"] = "e" * 64
    roles = {
        key: f"thor/{key}.json"
        for key in ("helper", "provider", "engine", "vision_build", "calibration", "helper_build")
    }
    pi05["thor"] = roles
    for key in ("helper", "provider", "engine"):
        put(roles[key], {key: "fixture"})
    put(
        roles["vision_build"],
        {
            "scope": "pi05-thor-tensorrt-vision-build",
            "target": "sm_110",
            "precision": "fp8",
            "fp8_scope": "mlp-only",
            "quantized_linears": list(range(54)),
            "input_shape": [2, 3, 224, 224],
            "output_shape": [2, 256, 2048],
            "source_vision_sha256": manifest["files"][pi05["vision"]]["sha256"],
            "engine_sha256": manifest["files"][roles["engine"]]["sha256"],
        },
    )
    put(
        roles["calibration"],
        {
            "scope": "pi05-thor-nvfp4-calibration",
            "effective_weight_sha256": "e" * 64,
            "vision_sha256": manifest["files"][roles["engine"]]["sha256"],
            "global_scales": {"968": [[1.0, 2.0]] * 17},
        },
    )
    put(
        roles["helper_build"],
        {
            "scope": "pi05-thor-vision-runtime-build",
            "library_sha256": manifest["files"][roles["helper"]]["sha256"],
            "provider_sha256": manifest["files"][roles["provider"]]["sha256"],
        },
    )
    return manifest


@pytest.mark.parametrize("precision", ["bf16", "thor_fp8"])
def test_thor_execution_target_and_assets_are_admitted(tmp_path, precision):
    tmp_path = tmp_path / "bundle"
    manifest = thor_bundle(tmp_path, precision)
    validate_execution_target(tmp_path, manifest)
    validate(tmp_path, manifest)


@pytest.mark.parametrize(
    "role,field,value",
    [
        ("calibration", "effective_weight_sha256", "f" * 64),
        ("calibration", "vision_sha256", "f" * 64),
        ("calibration", "global_scales", {"522": [[1.0, 2.0]] * 17}),
        ("calibration", "global_scales", {"968": [[1.0, 0.0]] * 17}),
        ("calibration", "global_scales", {"968": [[1.0, 2.0]] * 16}),
        ("vision_build", "source_vision_sha256", "f" * 64),
        ("vision_build", "precision", "fp16"),
        ("helper_build", "provider_sha256", "f" * 64),
        ("helper_build", "library_sha256", "f" * 64),
    ],
)
def test_thor_rejects_rebound_assets(tmp_path, role, field, value):
    tmp_path = tmp_path / "bundle"
    manifest = thor_bundle(tmp_path)
    path = tmp_path / manifest["runtime"]["pi05"]["thor"][role]
    report = json.loads(path.read_text())
    report[field] = value
    write_json(path, report)
    with pytest.raises((ArtifactError, ValueError), match="Pi05|PI0.5"):
        validate(tmp_path, manifest)


def test_thor_cannot_silently_drop_calibration_or_claim_bf16(tmp_path):
    tmp_path = tmp_path / "bundle"
    manifest = thor_bundle(tmp_path)
    altered = copy.deepcopy(manifest)
    del altered["runtime"]["pi05"]["thor"]
    with pytest.raises(ArtifactError):
        validate(tmp_path, altered)
    altered = copy.deepcopy(manifest)
    altered["plan"] = "bf16_device_kv_full_graph"
    with pytest.raises(ArtifactError, match="precision"):
        validate(tmp_path, altered)
    altered = copy.deepcopy(manifest)
    del altered["files"][altered["runtime"]["pi05"]["thor"]["calibration"]]
    with pytest.raises(ArtifactError, match="inventory"):
        validate(tmp_path, altered)


@pytest.mark.parametrize("plan,precision", [("bf16_mixed", "bf16"), ("thor_fp8", "thor_fp8")])
def test_thor_public_arguments_reach_rust_child_parser(monkeypatch, tmp_path, plan, precision):
    import contextlib
    import io
    import signal
    import sys
    from types import SimpleNamespace
    from dexinf import cli
    from dexinf.models.pi05 import upstream
    from dexinf.models.pi05.building import auto_build_rust as child

    monkeypatch.setattr(
        cli,
        "resolve_model",
        lambda *a, **kw: SimpleNamespace(
            definition={"family": "pi05"}, model_id="pi05-libero", path=tmp_path
        ),
    )
    monkeypatch.setattr(upstream, "verify_lerobot", lambda _: None)
    seen = {}

    def build(**kwargs):
        seen.update(kwargs)
        return {
            "runtime": "pi05-rust-libtorch",
            "content_sha256": "a" * 64,
            "effective_weight_sha256": "b" * 64,
        }

    def run(command, **kwargs):
        assert command[2] == "dexinf.models.pi05.building.auto_build_rust"
        output = io.StringIO()
        previous = signal.getsignal(signal.SIGTERM)
        try:
            with monkeypatch.context() as local, contextlib.redirect_stdout(output):
                local.setattr(sys, "argv", command[2:])
                child.main()
        finally:
            signal.signal(signal.SIGTERM, previous)
        return SimpleNamespace(returncode=0, stdout=output.getvalue(), stderr="")

    monkeypatch.setattr(child, "build", build)
    monkeypatch.setattr("dexinf.build.process.run_build", run)
    args = [
        "optimize",
        "--model",
        str(tmp_path),
        "--plan",
        plan,
        "--target",
        "nvidia/thor",
        "--out",
        str(tmp_path / "out"),
        "--pi05-auto-build",
        "--pi05-runtime",
        "rust",
        "--pi05-sampling-mode",
        "raw_euler_steps",
        "--pi05-sampling-steps",
        "2",
    ]
    for flag in (
        "--openpi-source",
        "--pi05-lerobot-source",
        "--runtime-source",
        "--pi05-sentencepiece-source",
        "--pi05-libjpeg-source",
    ):
        args += [flag, str(tmp_path)]
    if precision == "thor_fp8":
        args += [
            "--pi05-flashrt-root",
            str(tmp_path),
            "--pi05-calibration-images",
            str(tmp_path / "calibration.npz"),
        ]
    assert cli._run(cli.parser().parse_args(args)) == 0
    assert seen["cuda_target"] == "sm_110" and seen["precision"] == precision
    assert seen["sampling_steps"] == 2
    assert seen["calibration_images"] == (
        tmp_path / "calibration.npz" if precision == "thor_fp8" else None
    )


def test_thor_stages_keep_internal_cpp_dispatch_when_loaded_globally(tmp_path):
    import ctypes
    import shutil
    import subprocess
    from dexinf.models.pi05.native_contract import STAGES
    from dexinf.models.pi05.building.native import command_for

    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler required for shared-library dispatch regression")
    stage = next(row for row in STAGES if row[1] == "prefix_qkv.cu")
    command = command_for(stage, tmp_path / "stage.so", "nvcc", cxx, arch="110")
    flags = [arg.replace("-Xlinker=", "-Wl,") for arg in command if arg.startswith("-Xlinker=")]
    handles = []
    for index, rows in enumerate((10, 968)):
        source = tmp_path / f"stage{index}.cc"
        source.write_text(f"""
namespace pi05_dispatch_test {{
struct LinearSet {{ __attribute__((noinline)) int rows() {{ return {rows}; }} }};
}}
extern "C" int stage{index}() {{ return pi05_dispatch_test::LinearSet().rows(); }}
""")
        library = tmp_path / f"stage{index}.so"
        subprocess.run(
            [cxx, "-std=c++17", "-O0", "-shared", "-fPIC", *flags, str(source), "-o", str(library)],
            check=True,
            capture_output=True,
        )
        handles.append(ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL))
    assert handles[0].stage0() == 10
    assert handles[1].stage1() == 968
