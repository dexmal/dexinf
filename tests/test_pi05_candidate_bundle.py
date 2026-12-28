"""The PI0.5 artifact copy must be portable and fail on changed native code."""

from __future__ import annotations

import pytest

from dexinf.artifacts import ArtifactError
from dexinf.cli import _run, parser
from dexinf.models.pi05 import candidate_bundle as bundle


def test_raw_optimize_extracts_model_once_into_atomic_bundle(tmp_path, monkeypatch):
    from dexinf.models.pi05.building import inference_weights as pi05_extract_inference_weights

    native = tmp_path / "native"
    native.mkdir()
    for name in bundle.NATIVE_FILES:
        (native / name).write_bytes(b"native")
    vision = tmp_path / "vision.ts"
    vision.write_bytes(b"vision")
    report = tmp_path / "report.json"
    report.write_text("{}")
    identity = {"source_model_sha256": "a" * 64, "effective_weight_sha256": "b" * 64}
    monkeypatch.setattr(bundle, "_verify_components", lambda *_: identity)
    extraction_paths = []

    def fake_extract(_raw, _converted, _openpi, model):
        extraction_paths.append(model)
        model.mkdir()
        for name in bundle.MODEL_FILES:
            (model / name).write_bytes(name.encode())

    monkeypatch.setattr(pi05_extract_inference_weights, "extract", fake_extract)
    original_copyfile = bundle.shutil.copyfile
    copied = []

    def record_copy(source, destination):
        copied.append(str(source))
        return original_copyfile(source, destination)

    monkeypatch.setattr(bundle.shutil, "copyfile", record_copy)
    output = tmp_path / "bundle"
    manifest = bundle.optimize_from_raw(
        tmp_path, tmp_path, tmp_path, vision, report, native, output
    )

    assert len(extraction_paths) == 1
    assert not any("model/" in source for source in copied)
    assert (output / "model/weights.safetensors").is_file()
    assert bundle.verify_candidate_bundle(output) == manifest


def test_candidate_bundle_dereferences_libraries_and_rejects_tampering(tmp_path, monkeypatch):
    model = tmp_path / "model"
    native = tmp_path / "native"
    model.mkdir()
    native.mkdir()
    for name in bundle.MODEL_FILES:
        (model / name).write_bytes(name.encode())
    real_library = tmp_path / "library.so"
    real_library.write_bytes(b"native-library")
    for name in bundle.NATIVE_FILES:
        (native / name).symlink_to(real_library)
    vision = tmp_path / "vision.ts"
    vision.write_bytes(b"vision")
    report = tmp_path / "vision-report.json"
    report.write_bytes(b"{}")
    identity = {"source_model_sha256": "a" * 64, "effective_weight_sha256": "b" * 64}
    monkeypatch.setattr(bundle, "_verify_components", lambda *_: identity)

    output = tmp_path / "bundle"
    manifest = bundle.assemble_candidate_bundle(model, vision, report, native, output)
    assert manifest["validated_quality"] is False
    assert not (output / "native" / bundle.NATIVE_FILES[0]).is_symlink()
    assert bundle.verify_candidate_bundle(output) == manifest

    import hashlib
    import json
    from tools.scripts.pi05_candidate_bundle_repack import repack

    content = real_library.read_bytes()
    provenance = {
        "schema_version": 1,
        "scope": "pi05-native-sm89-build-provenance",
        "target": "sm_89",
        "libraries": {
            name: {
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
                "source_sha256": "c" * 64,
                "required_symbol": "pi05_test_symbol",
            }
            for name in bundle.NATIVE_FILES
        },
    }
    (native / bundle.NATIVE_BUILD_MANIFEST).write_text(json.dumps(provenance))
    repacked = tmp_path / "bundle-with-provenance"
    repacked_manifest = repack(output, native, repacked)
    assert (
        repacked_manifest["native_build_manifest_sha256"]
        == hashlib.sha256((native / bundle.NATIVE_BUILD_MANIFEST).read_bytes()).hexdigest()
    )
    assert bundle._verify_native_build_manifest(repacked / "native") == provenance
    assert bundle.verify_candidate_bundle(repacked) == repacked_manifest

    (output / "native" / bundle.NATIVE_FILES[0]).write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="content mismatch"):
        bundle.verify_candidate_bundle(output)


def test_candidate_bundle_preserves_and_checks_native_build_provenance(tmp_path, monkeypatch):
    import hashlib
    import json
    from dexinf.models.pi05.building.native import EXTRA_REQUIRED_SYMBOLS

    model = tmp_path / "model"
    native = tmp_path / "native"
    model.mkdir()
    native.mkdir()
    for name in bundle.MODEL_FILES:
        (model / name).write_bytes(name.encode())
    records = {}
    for name in bundle.NATIVE_FILES:
        content = name.encode()
        (native / name).write_bytes(content)
        records[name] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
            "source_sha256": "c" * 64,
            "required_symbol": "pi05_test_symbol",
            "required_symbols": ["pi05_test_symbol", *EXTRA_REQUIRED_SYMBOLS.get(name, ())],
        }
    provenance = {
        "schema_version": 1,
        "scope": "pi05-native-sm89-build-provenance",
        "target": "sm_89",
        "libraries": records,
    }
    (native / bundle.NATIVE_BUILD_MANIFEST).write_text(json.dumps(provenance))
    vision = tmp_path / "vision.ts"
    vision.write_bytes(b"vision")
    report = tmp_path / "vision-report.json"
    report.write_text(
        json.dumps(
            {
                "scope": "pi05-torchscript-vision-export-fixed-input-diagnostic",
                "source_model_sha256": "a" * 64,
                "vision_sha256": hashlib.sha256(vision.read_bytes()).hexdigest(),
                "bitwise_mismatches": [0, 0, 0],
            }
        )
    )
    monkeypatch.setattr(
        "dexinf.models.pi05.building.inference_weights.verify_candidate",
        lambda *_: {"source_model_sha256": "a" * 64, "effective_weight_sha256": "b" * 64},
    )

    output = tmp_path / "bundle"
    manifest = bundle.assemble_candidate_bundle(model, vision, report, native, output)
    assert manifest["native_build_manifest_sha256"]
    assert (output / "native" / bundle.NATIVE_BUILD_MANIFEST).is_file()
    assert bundle.verify_candidate_bundle(output) == manifest

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    fixture = evidence / "vision-fixture.npz"
    fixture.write_bytes(b"three saved image and output arrays")
    fixture_hash = hashlib.sha256(fixture.read_bytes()).hexdigest()
    (evidence / "conversion.json").write_text(
        json.dumps(
            {
                "model_id": "pi05-libero",
                "source_model_sha256": "a" * 64,
                "inference_weight_identity": {"effective_weight_sha256": "b" * 64},
            }
        )
    )
    (evidence / "vision-independent.json").write_text(
        json.dumps(
            {
                "scope": "pi05-openpi-free-torchscript-vision-fixed-input-diagnostic",
                "artifact_sha256": hashlib.sha256(vision.read_bytes()).hexdigest(),
                "fixture_sha256": fixture_hash,
                "bitwise_mismatches": [0, 0, 0],
                "exact": True,
                "openpi_imported": False,
                "transformers_imported": False,
            }
        )
    )
    vision_report = json.loads(report.read_text())
    vision_report["fixture_sha256"] = fixture_hash
    report.write_text(json.dumps(vision_report))
    evidenced = tmp_path / "bundle-with-evidence"
    evidenced_manifest = bundle.assemble_candidate_bundle(
        model, vision, report, native, evidenced, evidence
    )
    assert set(evidenced_manifest["files"]) >= {
        f"evidence/{name}" for name in bundle.EVIDENCE_FILES
    }
    assert bundle.verify_candidate_bundle(evidenced) == evidenced_manifest
    (evidenced / "evidence/vision-fixture.npz").write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="content mismatch"):
        bundle.verify_candidate_bundle(evidenced)
    independent = json.loads((evidence / "vision-independent.json").read_text())
    independent["openpi_imported"] = True
    (evidence / "vision-independent.json").write_text(json.dumps(independent))
    with pytest.raises(ArtifactError, match="independent build evidence"):
        bundle.assemble_candidate_bundle(
            model, vision, report, native, tmp_path / "bundle-bad-evidence", evidence
        )

    bad_provenance = json.loads((native / bundle.NATIVE_BUILD_MANIFEST).read_text())
    bad_provenance["libraries"][bundle.NATIVE_FILES[0]]["required_symbols"] = [
        "pi05_test_symbol",
        "pi05_test_symbol",
    ]
    (native / bundle.NATIVE_BUILD_MANIFEST).write_text(json.dumps(bad_provenance))
    with pytest.raises(ArtifactError, match="build provenance differs"):
        bundle.assemble_candidate_bundle(
            model, vision, report, native, tmp_path / "bundle-bad-symbols"
        )
    (native / bundle.NATIVE_BUILD_MANIFEST).write_text(json.dumps(provenance))

    (output / "native" / bundle.NATIVE_FILES[0]).write_bytes(b"tampered")
    with pytest.raises(ArtifactError, match="content mismatch"):
        bundle.verify_candidate_bundle(output)
    (native / bundle.NATIVE_FILES[0]).write_bytes(b"changed-before-packaging")
    with pytest.raises(ArtifactError, match="build provenance differs"):
        bundle.assemble_candidate_bundle(
            model, vision, report, native, tmp_path / "bundle-tampered-source"
        )


def test_pi05_native_runtime_rejects_incompatible_gpu_architecture():
    from types import SimpleNamespace
    from tools.scripts.pi05_candidate_native_server import require_native_device

    queried = []

    def capability(device):
        queried.append(device)
        return (8, 9) if device == "cuda:1" else (8, 0)

    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=capability))
    require_native_device(torch, "cuda:1", None)
    with pytest.raises(ValueError, match=r"cuda:0 reports sm_80"):
        require_native_device(torch, "cuda:0", None)
    assert queried == ["cuda:1", "cuda:0"]
