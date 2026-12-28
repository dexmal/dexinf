"""Formal build boundaries, source snapshots and calibration inputs."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dexinf.artifacts import hash_file
from dexinf.models.pi05.source_identity import SOURCE_FILES, source_hashes


ROOT = Path(__file__).resolve().parents[1]
BUILDING = ROOT / "dexinf/models/pi05/building"


def test_formal_build_closure_does_not_import_tools():
    paths = [
        *BUILDING.glob("*.py"),
        *[
            ROOT / "dexinf/models/pi05" / name
            for name in (
                "build.py",
                "build_from_assets.py",
                "candidate_bundle.py",
                "thor_runtime.py",
            )
        ],
    ]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("tools"), path
            elif isinstance(node, ast.Import):
                assert all(not name.name.startswith("tools") for name in node.names), path
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "tools.scripts." not in node.value, path


def test_container_native_build_uses_package_cli(monkeypatch, tmp_path):
    from dexinf.models.pi05.building import auto_build

    seen = []
    monkeypatch.setattr(auto_build, "_run", lambda *args, **kwargs: seen.append((args, kwargs)))
    auto_build.build_native_component(
        tmp_path / "native", builder_image="sha256:" + "a" * 64, nvcc="nvcc", cxx="g++"
    )
    assert len(seen) == 1
    command = seen[0][0][0]
    assert command[command.index("sha256:" + "a" * 64) + 1 :][:2] == [
        "-m",
        "dexinf.models.pi05.building.native",
    ]


@pytest.mark.parametrize("module", ["auto_build", "auto_build_rust", "native", "thor_calibrate"])
def test_build_module_cli_from_another_directory(tmp_path, module):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "dexinf.models.pi05.building." + module, "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_source_receipt_covers_build_implementation():
    hashes = source_hashes()
    for path in BUILDING.glob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        assert relative in SOURCE_FILES
        assert hashes[relative] == hash_file(path)
    from dexinf.models.pi05.building.native import ROOT as native_root, SOURCE

    assert native_root == ROOT
    assert SOURCE == ROOT / "runtime/native/pi05"


def test_snapshot_keeps_formal_sources_generators_and_native_inputs(tmp_path):
    from dexinf.models.pi05.building.auto_build_rust import snapshot_workspace

    snapshot = tmp_path / "source"
    inventory = snapshot_workspace(ROOT, snapshot)
    for name in (
        "dexinf/models/pi05/building/conversion.py",
        "dexinf/models/pi05/building/expert_attention.py",
        "dexinf/models/pi05/building/calibration_prefix.py",
        "runtime/native/pi05/model_libtorch.h",
        "runtime/native/pi05/stage_api.h",
        "runtime/native/pi05/tokenizer_sentencepiece.h",
        "runtime/native/pi05/image_jpeg.c",
        "runtime/native/common/cuda/include/dexinf/cuda/context.h",
    ):
        assert inventory[name] == hash_file(ROOT / name) == hash_file(snapshot / name)


def test_calibration_aggregates_prefix_scales_without_diagnostic_server(monkeypatch, tmp_path):
    from dexinf.models.pi05.building import thor_calibrate, calibration_prefix

    seen = []

    class Backend:
        prefix_tokens = 968
        manifest = {"effective_weight_sha256": "e" * 64}

        def __init__(self, *args, **kwargs):
            self.prefix = SimpleNamespace(quantization_scales=lambda: np.full((17, 2), len(seen)))

        def infer(self, request):
            seen.append(request)

        def close(self):
            seen.append("closed")

    monkeypatch.setattr(calibration_prefix, "PrefixCalibration", Backend)
    monkeypatch.setattr(
        thor_calibrate, "cohort", lambda _: [{"instruction": "one"}, {"instruction": "two"}]
    )
    monkeypatch.setitem(sys.modules, "tools.scripts.pi05_candidate_native_server", None)
    engine = tmp_path / "vision.engine"
    images = tmp_path / "images.npz"
    engine.write_bytes(b"engine")
    images.write_bytes(b"cohort")
    args = SimpleNamespace(
        root=tmp_path,
        native=tmp_path,
        vision_engine=engine,
        images=images,
        out=tmp_path / "calibration.json",
        margin=1.05,
    )
    thor_calibrate.calibrate(args)
    report = thor_calibrate.verify_calibration(args.out, "e" * 64, hash_file(engine))
    assert len(seen) == 4 and seen[-1] == "closed"
    assert report["observed_global_scales"] == {"968": [[3, 3]] * 17}
    assert np.allclose(report["global_scales"]["968"], 3 * np.float32(1.05))


@pytest.mark.parametrize("prefix_tokens", [968, 522])
def test_calibration_prefix_preserves_masked_camera_and_text_geometry(monkeypatch, prefix_tokens):
    from dexinf.models.pi05.building import calibration_prefix as module

    seen = {}
    transformed = {
        "image_mask": {"one": True, "two": True, "masked": False},
        "image": {"masked": np.zeros(1)},
        "tokenized_prompt_mask": np.arange(200) < 12,
    }

    class Tokens:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.arange(200)

    backend = module.PrefixCalibration.__new__(module.PrefixCalibration)
    backend.torch = SimpleNamespace(inference_mode=nullcontext)
    backend.device = "cuda:0"
    backend.prefix_tokens = prefix_tokens
    backend.thor_optimized = True
    backend.device_prefix_bridge = False
    backend.frontend = SimpleNamespace(
        IMAGE_KEYS=("one", "two", "masked"),
        input=lambda _: transformed,
        model_inputs=lambda *args, **kwargs: ([1, 2, 0], None, Tokens(), None, None),
    )
    backend.vision = SimpleNamespace(
        encode_images=lambda images, **kwargs: [
            np.full((1, 256, 2), value, np.uint16) for value in images
        ]
    )
    backend.text = SimpleNamespace(run=lambda _: np.full((1, 200, 2), 9, np.uint16))
    backend.prefix = SimpleNamespace(
        run_device_kv=lambda bits, mask, *args: seen.update(bits=bits, mask=mask)
    )
    monkeypatch.setattr(module, "bits", lambda value: value)
    monkeypatch.setattr(module, "upstream_observation", lambda value: value)
    backend.infer({})
    assert seen["bits"].shape == (1, prefix_tokens, 2)
    expected_mask = np.concatenate(
        (
            np.ones(512, np.uint8),
            np.zeros(256, np.uint8) if prefix_tokens == 968 else [],
            np.arange(200 if prefix_tokens == 968 else 10) < 12,
        )
    )
    assert np.array_equal(seen["mask"], expected_mask)
    assert np.all(seen["bits"][:, -10:] == 9)


@pytest.mark.parametrize("valid_identity", [None, True, False])
def test_calibration_prefix_loads_discovered_native_calibration(
    monkeypatch, tmp_path, valid_identity
):
    from dexinf.models.pi05 import candidate_bundle, vision_tensorrt
    from dexinf.models.pi05.building import calibration_prefix as module

    seen = {}
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"weights")
    vision = tmp_path / "vision.ts"
    vision.write_bytes(b"vision")
    engine = tmp_path / "vision.engine"
    engine.write_bytes(b"engine")
    report = tmp_path / "vision.json"
    report.write_text(
        json.dumps(
            {
                "scope": "pi05-torchscript-vision-export-fixed-input-diagnostic",
                "source_model_sha256": "s" * 64,
                "vision_sha256": hash_file(vision),
                "bitwise_mismatches": [0, 0, 0],
            }
        )
    )
    calibration = tmp_path / "quantization.json"
    calibration.write_text(
        json.dumps(
            {
                "scope": "pi05-thor-nvfp4-calibration",
                "effective_weight_sha256": "e" * 64 if valid_identity else "wrong",
                "vision_sha256": hash_file(engine),
                "global_scales": {"968": [[1.0, 2.0]] * 17},
            }
        )
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        set_float32_matmul_precision=lambda _: None,
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        candidate_bundle, "_verify_native_build_manifest", lambda _: {"target": "sm_110"}
    )
    monkeypatch.setattr(
        candidate_bundle,
        "thor_components",
        lambda *args, **kwargs: {
            "vision_engine": engine,
            "quantization": None if valid_identity is None else calibration,
        },
    )
    monkeypatch.setattr(module, "require_native_device", lambda *args: None)
    monkeypatch.setattr(module, "require_native_precision", lambda *args: "thor_fp8")
    monkeypatch.setattr(module, "prefix_tokens", lambda _: 968)
    monkeypatch.setattr(
        module,
        "verify_candidate",
        lambda _: {"source_model_sha256": "s" * 64, "effective_weight_sha256": "e" * 64},
    )
    monkeypatch.setattr(module, "Pi05Tokenizer", lambda _: None)
    monkeypatch.setattr(module, "Pi05LiberoTransforms", lambda *args: None)
    monkeypatch.setattr(vision_tensorrt, "Pi05TensorRTVision", lambda *args, **kwargs: None)
    text = SimpleNamespace(native=SimpleNamespace(), close=lambda: seen.update(text_closed=True))
    prefix = SimpleNamespace(
        has_device_path=lambda: True,
        close=lambda: seen.update(prefix_closed=True),
        quantization_scales=lambda values: seen.update(scales=values),
    )
    monkeypatch.setattr(module, "NativeTextEmbedding", lambda *args, **kwargs: text)
    monkeypatch.setattr(module, "NativePrefixStack", lambda *args, **kwargs: prefix)
    if valid_identity is not False:
        backend = module.PrefixCalibration(tmp_path, vision, report, tmp_path, device="cuda:0")
        if valid_identity is None:
            assert "scales" not in seen
        else:
            assert seen["scales"] == [[1.0, 2.0]] * 17
        backend.close()
    else:
        with pytest.raises(ValueError, match="calibration identity differs"):
            module.PrefixCalibration(tmp_path, vision, report, tmp_path, device="cuda:0")
        assert "scales" not in seen
    assert seen["prefix_closed"] and seen["text_closed"]
