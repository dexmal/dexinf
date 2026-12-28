import copy
import hashlib
import json
import os

import pytest

from dexinf.models.pi05.building.execution_bundle import (
    linked,
    load_trt_plan,
    verify_trt_plan_composition,
)


def test_linked_uses_only_explicit_portable_library_path(tmp_path, monkeypatch):
    library = tmp_path / "lib"
    library.mkdir()
    binary = tmp_path / "dexinf"
    binary.write_bytes(b"ELF")
    seen = {}

    def check_output(command, **kwargs):
        seen.update(kwargs)
        return ""

    monkeypatch.setattr(
        "dexinf.models.pi05.building.execution_bundle.subprocess.check_output", check_output
    )
    monkeypatch.setenv("LD_LIBRARY_PATH", "/historical/path")
    assert linked(binary, library) == {}
    assert seen["env"]["LD_LIBRARY_PATH"] == str(library)
    assert os.environ["LD_LIBRARY_PATH"] == "/historical/path"


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def test_prefix_calibration_is_bound_to_selected_vision_plan(tmp_path):
    candidate = tmp_path / "candidate"
    (candidate / "vision").mkdir(parents=True)
    vision_bytes = b"vision"
    (candidate / "vision/pi05-vision.ts").write_bytes(vision_bytes)
    weights_sha = _sha(b"weights")
    candidate_manifest = {"files": {"model/weights.safetensors": {"sha256": weights_sha}}}
    helper_sha, engine_sha, native_sha = map(
        lambda value: _sha(value), (b"helper", b"engine", b"native")
    )
    calibration = {
        "effective_vision_precision": "fp16_tensorrt",
        "assets": {
            "library_sha256": native_sha,
            "weights_sha256": weights_sha,
            "vision_sha256": _sha(vision_bytes),
            "vision_backend": "fp16_tensorrt_batch2",
            "vision_trt_helper_sha256": helper_sha,
            "vision_trt_engine_sha256": engine_sha,
        },
    }
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(calibration))
    calibration_record = {
        "sha256": _sha(calibration_path.read_bytes()),
        "size_bytes": calibration_path.stat().st_size,
    }
    prefix = {
        "assets": {"calibration": {"path": str(calibration_path)}},
        "provenance": {
            "calibration": calibration_record,
            "effective_vision_precision": "fp16_tensorrt",
        },
    }
    vision = {
        "provenance": {
            "vision_sha256": _sha(vision_bytes),
            "helper": {"library": {"sha256": helper_sha}},
            "engine": {"sha256": engine_sha},
        }
    }
    verify_trt_plan_composition({"vision": vision, "prefix": prefix}, candidate, candidate_manifest)

    for mutation in ("missing", "helper", "engine", "precision"):
        plans = {"vision": copy.deepcopy(vision), "prefix": copy.deepcopy(prefix)}
        if mutation == "missing":
            del plans["vision"]
        elif mutation == "helper":
            plans["vision"]["provenance"]["helper"]["library"]["sha256"] = "0" * 64
        elif mutation == "engine":
            plans["vision"]["provenance"]["engine"]["sha256"] = "0" * 64
        else:
            plans["prefix"]["provenance"]["effective_vision_precision"] = (
                "frozen_torchscript_mixed_fp32_bf16"
            )
        with pytest.raises(ValueError):
            verify_trt_plan_composition(plans, candidate, candidate_manifest)


def test_vision_only_plan_is_bound_to_candidate_vision_bytes(tmp_path):
    vision_sha = _sha(b"vision")
    manifest = {
        "source_model_sha256": _sha(b"model"),
        "effective_weight_sha256": _sha(b"effective"),
        "files": {"vision/pi05-vision.ts": {"sha256": vision_sha}},
    }
    plan = {
        "schema_version": 1,
        "kind": "pi05-trt-bundle-input",
        "backend": "vision",
        "assets": {},
        "provenance": {
            "kind": "pi05-vision-trt-provenance",
            "source_model_sha256": manifest["source_model_sha256"],
            "effective_weight_sha256": manifest["effective_weight_sha256"],
            "vision_sha256": vision_sha,
            "quality_claim": False,
            "prefix_tokens": 544,
        },
    }
    path = tmp_path / "vision-plan.json"
    path.write_text(json.dumps(plan))
    load_trt_plan(path, "vision", manifest)
    plan["provenance"]["vision_sha256"] = "0" * 64
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        load_trt_plan(path, "vision", manifest)
