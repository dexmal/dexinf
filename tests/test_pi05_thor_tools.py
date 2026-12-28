"""CPU regressions for Thor execution-bundle tool and diagnostic dependencies."""

import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dexinf.artifacts import ArtifactError, hash_file, write_json
from dexinf.targets import target_identity
from tools.diagnostics import pi05_rust_execution_smoke as smoke
from dexinf.models.pi05.building.auto_build_rust import snapshot_workspace


@pytest.mark.parametrize("precision", ["bf16_mixed", "thor_fp8"])
def test_execution_smoke_checks_thor_metadata(precision):
    fp8 = precision == "thor_fp8"
    model = {
        "schema_version": 1,
        "runtime": "pi05-rust-libtorch",
        "family": "pi05",
        "variant": "base",
        "model_id": "pi05-libero",
        "target": {"name": "nvidia/thor", "compute_capability": "11.0"},
        "plan": "thor_fp8_device_kv_full_graph" if fp8 else "bf16_device_kv_full_graph",
        "source_model_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "candidate": True,
        "batch_size": 1,
        "chunk_size": 10,
        "action_dim": 7,
        "state_dim": 8,
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "sampling_mode": "legacy_euler_t10",
        "sampling_steps": 10,
        "noise_mode": "request_local",
        "noise_protocol": "pi05-request-id-sha256-boxmuller-f32-v1",
        "noise_seed": 42,
        "text_geometry": {
            "prefix_tokens": 968,
            "physical_text_slots": 200,
            "input_text_slots": 200,
            "max_valid_text_tokens": 200,
            "oversize_behavior": "reject",
        },
        "precision": {
            "weights": "bf16",
            "vision": "tensorrt_mlp_fp8_batch2" if fp8 else "torchscript_native_precision",
            "prefix_mlp": "native_nvfp4" if fp8 else "native_cuda_bf16",
            "expert_mlp": "native_w8a8" if fp8 else "native_bf16",
            "noise": "fp32",
            "euler": "fp32-separate-mul-add",
            "denoising_steps": 10,
        },
    }
    runtime = {"text_geometry": model["text_geometry"]}
    if precision == "thor_fp8":
        runtime["thor"] = {}
    manifest = {
        "family": model["family"],
        "variant": model["variant"],
        "model_id": model["model_id"],
        "target": model["target"],
        "plan": model["plan"],
        "source": {"model_sha256": model["source_model_sha256"]},
        "runtime": {"pi05": runtime},
    }
    smoke.verify_model(model, manifest, model["bundle_sha256"], model["noise_seed"])
    for key, value in (
        ("target", {"name": "nvidia/rtx4090d", "compute_capability": "8.9"}),
        ("runtime", "pi05-native-candidate-torchscript-vision"),
        ("noise_mode", "sampled"),
        ("precision", {}),
        ("text_geometry", {"prefix_tokens": 544}),
        ("bundle_sha256", "0" * 64),
    ):
        altered = copy.deepcopy(model)
        altered[key] = value
        with pytest.raises(AssertionError):
            smoke.verify_model(altered, manifest, model["bundle_sha256"], model["noise_seed"])
    sampled = {**model, "noise_seed": None, "noise_mode": "sampled", "noise_protocol": None}
    smoke.verify_model(sampled, manifest, model["bundle_sha256"], None)


def test_execution_smoke_has_no_torch_or_local_experiment_dependency():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['torch'] = None
sys.modules['openpi'] = None
sys.modules['tools.scripts.pi05_thor_model_smoke'] = None
sys.modules['tools.scripts.pi05_candidate_native_server'] = None
from tools.diagnostics.pi05_rust_execution_smoke import run, verify_model
assert callable(run) and callable(verify_model)
""",
        ],
        check=True,
    )


def test_execution_smoke_checks_4090_bundle_metadata():
    geometry = {
        "prefix_tokens": 544,
        "physical_text_slots": 32,
        "input_text_slots": 200,
        "max_valid_text_tokens": 32,
        "oversize_behavior": "reject",
    }
    manifest = {
        "family": "pi05",
        "variant": "base",
        "model_id": "pi05-libero",
        "target": {"name": "nvidia/rtx4090d", "compute_capability": "8.9"},
        "plan": "bf16_device_kv_full_graph_vision_fp16_trt_prefix_fp8_trt",
        "source": {"model_sha256": "1" * 64},
        "runtime": {
            "pi05": {
                "text_geometry": geometry,
                "sampling": {"mode": "raw_euler_steps", "diffusion_steps": 2},
                "accelerators": {"vision_trt": {}, "prefix_trt": {}},
            }
        },
    }
    model = {
        "schema_version": 1,
        "runtime": "pi05-rust-libtorch",
        "family": "pi05",
        "variant": "base",
        "model_id": "pi05-libero",
        "target": manifest["target"],
        "plan": manifest["plan"],
        "source_model_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "candidate": True,
        "batch_size": 1,
        "chunk_size": 10,
        "action_dim": 7,
        "state_dim": 8,
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "sampling_mode": "raw_euler_steps",
        "sampling_steps": 2,
        "noise_mode": "sampled",
        "noise_protocol": None,
        "noise_seed": None,
        "text_geometry": geometry,
        "precision": {
            "weights": "bf16",
            "vision": "tensorrt_fp16_batch2",
            "prefix_mlp": "tensorrt_fp8_e4m3_bf16_io",
            "expert_mlp": "native_bf16",
            "noise": "fp32",
            "euler": "fp32-separate-mul-add",
            "denoising_steps": 2,
        },
    }
    smoke.verify_model(model, manifest, "2" * 64, None)


@pytest.mark.parametrize("tool", ["pi05_rust_model_parity", "pi05_rust_policy_parity"])
@pytest.mark.parametrize("execution_bundle", [False, True])
def test_standalone_probes_reject_uncalibrated_fp8_before_loading_torch(
    tmp_path, monkeypatch, tool, execution_bundle
):
    from dexinf.models.pi05 import candidate_bundle

    write_json(tmp_path / "manifest.json", {"kind": "execution_bundle"} if execution_bundle else {})
    write_json(tmp_path / "native/build-manifest.json", {"precision": "thor_fp8"})
    monkeypatch.setattr(candidate_bundle, "verify_candidate_bundle", lambda _: {})
    monkeypatch.setitem(sys.modules, "torch", None)
    module = importlib.import_module("tools.diagnostics." + tool)
    with pytest.raises(ValueError, match="pi05_rust_execution_smoke"):
        module.run(tmp_path, tmp_path / "probe", [], tmp_path / "noise", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_native_probe_rejects_thor_fp8_before_allocating(tmp_path, monkeypatch):
    from tools.diagnostics.pi05_native_model_probe import run

    write_json(tmp_path / "build-manifest.json", {"command": ["-DPI05_THOR_MIXED_MODEL=1"]})
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="calibrated NVFP4"):
        run(SimpleNamespace(library=tmp_path / "libpi05-model-libtorch.so"))


def test_assembler_requires_thor_model_product_receipt_before_copying(tmp_path, monkeypatch):
    from dexinf.models.pi05.building import execution_bundle as assembler

    candidate = tmp_path / "candidate"
    write_json(
        candidate / "native/build-manifest.json",
        {
            "target": "sm_110",
            "target_contract": target_identity("nvidia/thor").stage_contract(),
            "precision": "bf16",
        },
    )
    model = tmp_path / "model"
    write_json(
        model / "build-manifest.json",
        {
            "stage_build_manifest_sha256": hash_file(candidate / "native/build-manifest.json"),
            "prefix_geometry": {"prefix_tokens": 968},
            "target": "sm_110",
        },
    )
    monkeypatch.setattr(assembler, "verify_candidate_bundle", lambda _: {})
    with pytest.raises(ValueError, match="Model build target contract differs"):
        assembler.build(
            candidate,
            model,
            tmp_path / "tokenizer",
            tmp_path / "jpeg",
            tmp_path / "dexinf",
            tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()
    receipt = json.loads((model / "build-manifest.json").read_text())
    receipt["target_contract"] = target_identity("nvidia/thor").stage_contract()
    write_json(model / "build-manifest.json", receipt)
    with pytest.raises(ValueError, match="Thor --bundle-providers is unsupported"):
        assembler.build(
            candidate,
            model,
            tmp_path / "tokenizer",
            tmp_path / "jpeg",
            tmp_path / "dexinf",
            tmp_path / "out",
            bundle_providers=True,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["dm05-libero", "dm05-robotwin2"])
def test_rust_snapshot_requires_shared_model_definitions(tmp_path, name):
    source = Path(__file__).parents[1]
    snapshot = tmp_path / "snapshot"
    snapshot_workspace(source, snapshot)
    (snapshot / f"dexinf/models/dm05/definitions/{name}.json").unlink()
    with pytest.raises(ArtifactError, match=name):
        snapshot_workspace(snapshot, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
