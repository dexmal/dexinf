from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from dexinf.build import BuildError, build_model, target_contract
from dexinf.build import core
from dexinf.integrations.opendm import source as upstream


@pytest.fixture
def model(tmp_path):
    checkpoint = tmp_path / "model with spaces"
    checkpoint.mkdir()
    return SimpleNamespace(
        path=checkpoint,
        definition={
            "family": "dm05",
            "model_id": "dm05-robotwin2",
            "cameras": ["head", "left", "right"],
            "chunk_size": 10,
            "sampling": {"steps": 10},
        },
        identity={"model_sha256": "a" * 64, "files": {}},
        effective_config={"chunk_size": 50},
    )


@pytest.mark.parametrize("target", ["nvidia/rtx4090d", "nvidia/thor"])
def test_prefix_fp8_plan_is_removed(model, tmp_path, target):
    with pytest.raises(ValueError, match="Unknown dm05 precision recipe"):
        build_model(model, plan="prefix_fp8", target=target, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "target",
    [
        "nvidia/h20",
        {"name": "nvidia/rtx4090d", "trt": "10.8"},
        {"name": "nvidia/rtx4090d", "cuda": ""},
    ],
)
def test_unknown_target_or_misspelled_version_rejected(target):
    with pytest.raises(ValueError):
        target_contract(target)


def test_target_exact_versions_do_not_imply_verification():
    target = target_contract({"name": "nvidia/rtx4090d", "tensorrt": "10.8.0.43", "cuda": "12.8"})
    assert target["expected_metadata"]["tensorrt"] == "10.8.0.43"
    assert "actual_metadata" not in target


@pytest.mark.parametrize(
    "plan,target,capability",
    [
        ("bf16_mixed", "nvidia/rtx4090d", [8, 9]),
        ("bf16_mixed", "nvidia/thor", [11, 0]),
        ("thor_fp8", "nvidia/thor", [11, 0]),
    ],
)
def test_precision_target_planning(model, tmp_path, monkeypatch, plan, target, capability):
    monkeypatch.delenv("DEXINF_OPENDM_SOURCE", raising=False)
    model.definition.update(model_id="dm05-libero", cameras=["head", "wrist"])
    model.effective_config["chunk_size"] = 10
    result = build_model(model, plan=plan, target=target, out=tmp_path / "out", dry_run=True)
    assert result.target["expected_metadata"]["compute_capability"] == capability
    assert (any("thor-quantized-weights" in r for r in result.requirements)) == (plan == "thor_fp8")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("plan,target", [("thor_fp8", "nvidia/rtx4090d")])
def test_invalid_precision_target_rejected_before_build(model, tmp_path, plan, target):
    with pytest.raises(ValueError, match="thor"):
        build_model(model, plan=plan, target=target, out=tmp_path / "out", dry_run=True)
    assert not (tmp_path / "out").exists()


def test_removed_build_arguments_and_unsafe_output_are_rejected(model, tmp_path, monkeypatch):
    monkeypatch.delenv("DEXINF_OPENDM_SOURCE", raising=False)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}")
    with pytest.raises(ValueError, match="Unknown dm05 build options"):
        build_model(
            model,
            plan="bf16_mixed",
            target="nvidia/rtx4090d",
            out=tmp_path / "out",
            calibration=calibration,
        )
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep").write_text("user artifact")
    with pytest.raises(ValueError, match="absent or empty"):
        build_model(model, plan="bf16_mixed", target="nvidia/rtx4090d", out=occupied)
    assert (occupied / "keep").read_text() == "user artifact"


def test_source_pin_and_dirty_source_fail_closed(tmp_path, monkeypatch):
    root = tmp_path / "upstream"
    (root / "opendm/infer").mkdir(parents=True)
    for name in upstream.MODULES:
        (root / "opendm/infer" / f"{name}.py").write_text("# test source\n")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    with pytest.raises(ValueError, match="checked out"):
        upstream.resolve_source(root)
    monkeypatch.setattr(upstream, "OPENDM_REVISION", git("rev-parse", "HEAD"))
    assert upstream.resolve_source(root) == root
    (root / "opendm/infer/shadow.py").write_text("# untracked import shadow")
    with pytest.raises(ValueError, match="clean"):
        upstream.resolve_source(root)


def test_command_failure_retains_log_and_never_reports_candidate(model, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "resolve_source", lambda _: tmp_path)
    monkeypatch.setattr(core, "subprocess_environment", lambda _: {})

    def fail(argv, **kwargs):
        kwargs["stdout"].write("real subprocess failure\n")
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(core.subprocess, "run", fail)
    with pytest.raises(BuildError, match="exited 7"):
        build_model(model, plan="bf16_mixed", target="nvidia/rtx4090d", out=tmp_path / "out")
    record = json.loads((tmp_path / "out/build-record.json").read_text())
    assert record["status"] == "planned"
    assert record["commands"][0]["status"] == "failed"
    assert Path(record["commands"][0]["log"]).read_text() == "real subprocess failure\n"


def test_vision_reuse_requires_source_and_environment_provenance(model, tmp_path):
    vision = tmp_path / "vision.engine"
    vision.write_bytes(b"actual engine bytes")
    destination = tmp_path / "copy.engine"
    metadata = {**core.TARGETS["nvidia/rtx4090d"], "tensorrt": "10.8.0.43", "cuda": "12.8"}
    with pytest.raises(ValueError, match="provenance"):
        core._import_vision(vision, destination, model, metadata)
    provenance = {
        "schema": "dexinfer.vision.v1",
        "source_model_sha256": model.identity["model_sha256"],
        "num_images": 3,
        "build_metadata": metadata,
        "sha256": hashlib.sha256(vision.read_bytes()).hexdigest(),
        "size_bytes": vision.stat().st_size,
    }
    sidecar = vision.with_name("vision.engine.json")
    sidecar.write_text(json.dumps(provenance))
    result = core._import_vision(vision, destination, model, metadata)
    assert destination.read_bytes() == vision.read_bytes()
    assert result["provenance"] == "dexinfer_vision_provenance"
    with pytest.raises(ValueError, match="tensorrt mismatch"):
        core._import_vision(vision, destination, model, {**metadata, "tensorrt": "10.16.1.11"})
    vision.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="bytes mismatch"):
        core._import_vision(vision, destination, model, metadata)


def test_successful_engine_build_keeps_native_and_quality_pending(model, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "resolve_source", lambda _: tmp_path)
    metadata = {**core.TARGETS["nvidia/rtx4090d"], "tensorrt": "10.8.0.43", "cuda": "12.8"}
    monkeypatch.setattr(
        core._Runner, "worker", lambda self, operation, request: {"build_metadata": metadata}
    )

    def run(self, module, args, *, label):
        Path(args[args.index("--engine-path") + 1]).write_bytes(b"fixture serialized engine")

    monkeypatch.setattr(core._Runner, "run", run)
    result = build_model(model, plan="bf16_mixed", target="nvidia/rtx4090d", out=tmp_path / "out")
    assert result.status == "candidate"
    assert "native_runtime_and_weight_pack" in result.pending
    assert "closed_loop_quality" in result.pending
    assert result.components["vision"]["sha256"]
    assert result.components["vision"]["path"] == "components/vision.engine"
    assert not (tmp_path / "out/manifest.json").exists()


def test_student_does_not_use_legacy_opendm_loader(model, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "resolve_source", lambda _: tmp_path)
    model.definition["sampling"] = {"method": "snapflow1", "steps": 1}

    def unexpected(*args, **kwargs):
        raise AssertionError("Unsupported student must not launch the old loader")

    monkeypatch.setattr(core._Runner, "worker", unexpected)
    result = build_model(model, plan="bf16_mixed", target="nvidia/rtx4090d", out=tmp_path / "out")
    assert result.status == "planned"
    assert any("target-time-aware" in item for item in result.requirements)
    assert not (tmp_path / "out").exists()
