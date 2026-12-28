import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dexinf.artifacts import ArtifactError
from dexinf.models.pi05.candidate_bundle import _verify_native_build_manifest
from dexinf.models.pi05.building.native import (
    CUDA_TARGETS,
    GEOMETRY_SOURCES,
    HOPPER_PRODUCTS,
    STAGES,
    cuda_product_token,
    command_for,
    native_scope,
    run,
    validate_target_contract,
)
from tools.scripts.pi05_candidate_native_server import require_cuda_target_device
from tools.diagnostics import pi05_import_prefix_fp8_ranges as import_ranges
from tools.diagnostics.pi05_package_trt_candidate import compatible_prefix_identity


def test_sm90_native_plan_is_explicit_and_keeps_sm89_default(tmp_path):
    sm89 = command_for(STAGES[0], tmp_path / "old.so", "nvcc", "g++")
    assert "-gencode=arch=compute_89,code=sm_89" in sm89

    plan = run(
        tmp_path / "native",
        nvcc="nvcc",
        cxx="g++",
        builder_image_id="image",
        dry_run=True,
        prefix_tokens=544,
        cuda_target="sm_90",
    )
    assert plan["target"] == "sm_90"
    assert all(
        "-gencode=arch=compute_90,code=sm_90" in command
        for command in plan["commands"]
        if command[0] == "nvcc"
    )
    h200 = run(
        tmp_path / "h200",
        nvcc="nvcc",
        cxx="g++",
        builder_image_id="image",
        dry_run=True,
        prefix_tokens=544,
        cuda_target="sm_90",
        gpu_product="h200",
    )
    assert h200["target_contract"] == HOPPER_PRODUCTS["h200"]
    assert all(
        "-gencode=arch=compute_90,code=sm_90" in command
        for command in h200["commands"]
        if command[0] == "nvcc"
    )


def test_thor_fp8_build_uses_common_scaled_gemm(tmp_path):
    plan = run(
        tmp_path / "native",
        nvcc="nvcc",
        cxx="g++",
        builder_image_id=None,
        dry_run=True,
        arch="110",
        precision="fp8",
    )
    for command in plan["commands"]:
        uses_fp8 = "-DPI05_THOR_FP8=1" in command
        assert any(arg.endswith("/common/cuda/src/scaled_gemm.cpp") for arg in command) is uses_fp8
        assert not any("/runtime/native/dm05/" in arg for arg in command)
    assert not Path("runtime/native/dm05/include/dm05_scaled_gemm.h").exists()
    assert not Path("runtime/native/dm05/src/dm05_scaled_gemm.cpp").exists()


@pytest.mark.parametrize("arch", ["89", "90", "110"])
@pytest.mark.parametrize("selector", ["arch", "cuda_target", "both"])
def test_native_target_selectors_produce_the_same_build(tmp_path, arch, selector):
    kwargs = {}
    if selector in ("arch", "both"):
        kwargs["arch"] = arch
    if selector in ("cuda_target", "both"):
        kwargs["cuda_target"] = f"sm_{arch}"
    plan = run(
        tmp_path / "native", nvcc="nvcc", cxx="g++", builder_image_id=None, dry_run=True, **kwargs
    )
    assert plan["target"] == f"sm_{arch}"
    assert plan["target_contract"] == CUDA_TARGETS[f"sm_{arch}"]
    assert all(
        f"-gencode=arch=compute_{arch},code=sm_{arch}" in command
        for command in plan["commands"]
        if command[0] == "nvcc"
    )


def test_native_target_selectors_reject_conflicting_isa_and_sm90_fp8(tmp_path):
    with pytest.raises(ValueError, match="same GPU ISA"):
        command_for(
            STAGES[0], tmp_path / "invalid.so", "nvcc", "g++", arch="110", cuda_target="sm_90"
        )
    with pytest.raises(ValueError, match="FP8 requires Thor"):
        command_for(
            STAGES[0], tmp_path / "invalid.so", "nvcc", "g++", cuda_target="sm_90", precision="fp8"
        )


@pytest.mark.parametrize("arch", ["89", "90", "110"])
@pytest.mark.parametrize("container", [False, True])
def test_auto_build_preserves_selected_target(tmp_path, monkeypatch, arch, container):
    from dexinf.models.pi05.building import auto_build

    captured = {}
    monkeypatch.setattr(auto_build, "build_native", lambda out, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(
        auto_build, "_run", lambda command, **kwargs: captured.update(command=command)
    )
    image = "sha256:" + "a" * 64 if container else None
    auto_build.build_native_component(
        tmp_path / "native", nvcc="nvcc", cxx="g++", builder_image=image, cuda_target=f"sm_{arch}"
    )
    if container:
        command = captured["command"]
        assert command[command.index("--arch") + 1] == arch
    else:
        assert captured["arch"] == arch


def test_product_tokens_and_legacy_sm89_contract_are_explicit():
    assert validate_target_contract("sm_89", None) == CUDA_TARGETS["sm_89"]
    assert cuda_product_token(HOPPER_PRODUCTS["h100"]) == "H100"
    assert cuda_product_token(HOPPER_PRODUCTS["h200"]) == "H200"
    source = Path("runtime/native/pi05/model_libtorch.cc").read_text()
    assert "cudaGetDeviceProperties" in source
    assert "PI05_CUDA_ARCH_MAJOR>=9&&std::strstr(properties.name,PI05_CUDA_PRODUCT)" in "".join(
        source.split()
    )


def test_native_provenance_accepts_pinned_sm90_and_rejects_relabel(tmp_path, monkeypatch):
    native = tmp_path / "native"
    native.mkdir()
    records = {}
    header_sha = "b" * 64
    for name, source, *_ in STAGES:
        path = native / name
        path.write_bytes(name.encode())
        records[name] = {
            "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            "source_sha256": "a" * 64,
            "required_symbol": "symbol",
            "source": source,
            "command": (
                ["nvcc", "-gencode=arch=compute_90,code=sm_90", "-DPI05_PREFIX_TOKENS=544"]
                if source.endswith(".cu")
                else ["g++", "-DPI05_PREFIX_TOKENS=544"]
            ),
            **(
                {
                    "geometry_dependencies": {
                        "prefix_tokens": 544,
                        "prefix_geometry_header_sha256": header_sha,
                    }
                }
                if source in GEOMETRY_SOURCES
                else {}
            ),
        }
    manifest = {
        "schema_version": 1,
        "scope": native_scope("sm_90"),
        "target": "sm_90",
        "target_contract": CUDA_TARGETS["sm_90"],
        "geometry": {
            "prefix_tokens": 544,
            "compiler_definition": "PI05_PREFIX_TOKENS=544",
            "header": "prefix_geometry.h",
            "header_sha256": header_sha,
            "dependent_sources": sorted(GEOMETRY_SOURCES),
        },
        "libraries": records,
    }
    (native / "build-manifest.json").write_text(json.dumps(manifest))
    assert _verify_native_build_manifest(native) == manifest

    manifest["target_contract"] = HOPPER_PRODUCTS["h200"]
    (native / "build-manifest.json").write_text(json.dumps(manifest))
    assert _verify_native_build_manifest(native) == manifest

    manifest["target_contract"] = CUDA_TARGETS["sm_89"]
    (native / "build-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="target provenance"):
        _verify_native_build_manifest(native)

    manifest["target_contract"] = CUDA_TARGETS["sm_90"]
    first_cuda = next(name for name, source, *_ in STAGES if source.endswith(".cu"))
    manifest["libraries"][first_cuda]["command"][1] = "-gencode=arch=compute_89,code=sm_89"
    (native / "build-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="SM90 compile target differs"):
        _verify_native_build_manifest(native)


def test_device_guard_uses_selected_cuda_target():
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            get_device_capability=lambda device: (9, 0) if device == "cuda:0" else (8, 9)
        )
    )
    require_cuda_target_device(torch, "cuda:0", "sm_90")
    require_cuda_target_device(torch, "cuda:1", "sm_89")
    with pytest.raises(ValueError, match="requires an sm_90 GPU"):
        require_cuda_target_device(torch, "cuda:1", "sm_90")
    with pytest.raises(ValueError, match="requires an sm_100 GPU"):
        require_cuda_target_device(torch, "cuda:0", "sm_100")


def test_student_trt_uses_frozen_base_prefix_identity():
    manifest = {
        "model_variant": "snapflow1",
        "effective_weight_sha256": "student-effective",
        "files": {"model/weights.safetensors": {"sha256": "student-weights"}},
        "frozen_prefix_proof": {
            "base_weights_sha256": "base-weights",
            "base_effective_weight_sha256": "base-effective",
        },
    }
    assert compatible_prefix_identity(manifest) == ("base-weights", "base-effective")


def test_imported_ranges_copy_hash_bound_validation_capture(tmp_path):
    def make_report(role):
        report = {
            "format_version": 2,
            "role": role,
            "scope": f"pi05-prefix-fp8-native-{role}-ranges",
            "quality_claim": False,
            "activation": "gelu",
            "cohort": {"sample_count": 1, "split": role},
            "geometry": {"prefix_tokens": 544},
            "layers": {"0": {}},
            "noise": "zero",
            "assets": {
                "weights_sha256": import_ranges.sha256(weights),
                "vision_sha256": import_ranges.sha256(vision),
            },
        }
        return report

    weights, vision = tmp_path / "weights", tmp_path / "vision"
    library, engine, helper = (tmp_path / name for name in ("library", "engine", "helper"))
    for path in (weights, vision, library, engine, helper):
        path.write_bytes(path.name.encode())
    capture = tmp_path / "source-validation.npz"
    capture.write_bytes(b"frozen validation capture")
    calibration, validation = make_report("calibration"), make_report("validation")
    validation["validation_capture"] = {
        "file": "validation.npz",
        "sha256": import_ranges.sha256(capture),
    }
    calibration_path, validation_path = tmp_path / "calibration.json", tmp_path / "validation.json"
    calibration_path.write_text(json.dumps(calibration))
    validation_path.write_text(json.dumps(validation))
    out = tmp_path / "imported"
    import_ranges.main(
        SimpleNamespace(
            calibration=calibration_path,
            validation=validation_path,
            validation_capture=capture,
            weights=weights,
            native_library=library,
            vision=vision,
            vision_engine=engine,
            vision_helper=helper,
            out=out,
            bundle_manifest_sha256="a" * 64,
        )
    )
    assert (out / "validation.npz").read_bytes() == capture.read_bytes()
    rebound = json.loads((out / "validation.json").read_text())
    assert rebound["imported_scale_source"]["fresh_calibration_claim"] is False
