"""CPU artifact fixtures; they do not claim engine deserialization or parity."""

import copy
import json
from pathlib import Path
import shutil

try:
    import tomllib
except ImportError:  # Python 3.10 still exercises all artifact checks.
    tomllib = None

import pytest

from dexinf.artifacts import (
    ArtifactError,
    file_record,
    hash_file,
    load_bundle,
    read_json,
    write_json,
)
from dexinf.build.bundle import assemble_candidate_bundle
from dexinf.build.core import BuildResult, target_contract
from dexinf.models import ResolvedModel, get_definition


def _write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict):
        write_json(path, value)
    else:
        path.write_bytes(value)
    return path


@pytest.fixture
def components(tmp_path, request):
    source_root = tmp_path / "source"
    for name in ("model.safetensors", "norm_stats.json", "tokenizer.json"):
        _write(source_root, name, b"fixture " + name.encode())
    definition = get_definition(getattr(request, "param", "dm05-libero"))
    effective = {
        "model_type": "dm05",
        "chunk_size": definition["chunk_size"],
        "action_dim": 32,
    }
    identity = {
        "source_uri": str(source_root),
        "revision": "fixture",
        "model_sha256": "a" * 64,
        "files": {p.name: file_record(p) for p in source_root.iterdir()},
    }
    source = ResolvedModel(source_root, definition, identity, effective)
    root = tmp_path / "candidate with spaces"
    root.mkdir()
    vision = _write(root, "components/vision.engine", b"fixture vision engine")
    target = target_contract("nvidia/rtx4090d")
    metadata = {
        **target["expected_metadata"],
        "tensorrt": "10.8.0.43",
        "cuda": "12.8",
        "torch": "2.10.fixture",
    }
    target["actual_metadata"] = copy.deepcopy(metadata)
    native_root = root / "components/native"
    _write(native_root, "runtime/model/config.json", effective)
    for name in ("norm_stats.json", "tokenizer.json"):
        shutil.copy2(source_root / name, native_root / "runtime/model" / name)
    _write(native_root, "runtime/weights.dm05w", b"fixture packed weights")
    _write(
        native_root,
        "runtime/weights.json",
        {"source_model_sha256": identity["files"]["model.safetensors"]["sha256"]},
    )
    for name in ("dexinf",):
        path = _write(native_root, "runtime/bin/" + name, b"#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    artifacts = {
        p.relative_to(native_root).as_posix(): {"path": str(p), **file_record(p)}
        for p in native_root.rglob("*")
        if p.is_file()
    }
    config = {
        "model_dir": "runtime/model",
        "weight_pack": "runtime/weights.dm05w",
        "vision_engine": "components/vision.engine",
        "sampling_mode": "legacy_euler",
        "diffusion_steps": 10,
        "image_keys": list(definition["cameras"]),
        "output_action_dim": definition["action_dim"],
        "chunk_size": definition["chunk_size"],
        "prefix_buckets": [896, 1024]
        if definition["model_id"] == "dm05-robotwin2"
        else [576, 704, 768, 896, 1024],
        "max_prefix_len": 1024,
        "tokenizer_max_length": 1024 if definition["model_id"] == "dm05-robotwin2" else 576,
        "add_state": definition["add_state"],
    }
    result = BuildResult(
        "candidate",
        str(root),
        "bf16_mixed",
        target,
        identity,
        components={
            "vision": {"path": "components/vision.engine", **file_record(vision)},
            "native": {
                "status": "candidate",
                "plan": "bf16_mixed",
                "target": target,
                "artifacts": artifacts,
                "runtime_config": config,
            },
        },
    )
    _write(root, "build-logs/log.txt", b"not a runtime dependency")
    _write(native_root, ".pack-source/model.safetensors", b"not a runtime dependency")
    _bf16_components(source, result)
    return source, result


def test_complete_candidate_layout_identity_and_pending_parity(components):
    source, result = components
    root = assemble_candidate_bundle(source, result)
    manifest = load_bundle(root, require_parity=False)
    assert manifest["status"] == "candidate"
    assert manifest["source"] == source.identity
    assert manifest["target"] == result.target
    assert manifest["runtime"]["dm05"]["vision_verification"] == "components/vision.engine.json"
    assert len([name for name in manifest["files"] if name.endswith(".engine")]) == 1
    assert not any(
        ".pack-source" in name or "build-logs" in name or "components/native" in name
        for name in manifest["files"]
    )
    if tomllib is not None:
        assert (
            tomllib.loads((root / "runtime/dm05.toml").read_text())
            == result.components["native"]["runtime_config"]
        )
    status = read_json(root / "validation/status.json")
    assert status["bundle_sha256"] == hash_file(root / "manifest.json")
    assert status["fixed_input"]["status"] == status["closed_loop"]["status"] == "pending"
    with pytest.raises(ArtifactError, match="parity"):
        load_bundle(root)
    with pytest.raises(ArtifactError, match="overwrite"):
        assemble_candidate_bundle(source, result)
    (root / "runtime/weights.dm05w").write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="mismatch"):
        load_bundle(root, require_parity=False)


@pytest.mark.parametrize(
    "broken",
    [
        "planned",
        "no_native",
        "native_planned",
        "missing_file",
        "wrong_hash",
        "escape_key",
        "escape_source",
        "symlink",
        "extra_config",
        "wrong_images",
        "wrong_prompt",
        "unbound_dependency",
        "nonexecutable",
    ],
)
def test_incomplete_unsafe_or_changed_components_never_publish(components, broken):
    source, result = components
    native = result.components["native"]
    root = Path(result.output_dir)
    weight = root / "components/native/runtime/weights.dm05w"
    if broken == "planned":
        result.status = "planned"
    elif broken == "no_native":
        result.components.pop("native")
    elif broken == "native_planned":
        native["status"] = "planned"
    elif broken == "missing_file":
        weight.unlink()
    elif broken == "wrong_hash":
        native["artifacts"]["runtime/weights.dm05w"]["sha256"] = "f" * 64
    elif broken == "escape_key":
        native["artifacts"]["../escaped"] = native["artifacts"]["runtime/weights.dm05w"]
    elif broken == "escape_source":
        native["artifacts"]["runtime/weights.dm05w"]["path"] = str(root / "../outside")
    elif broken == "symlink":
        outside = root / "copy"
        shutil.copy2(weight, outside)
        weight.unlink()
        weight.symlink_to(outside)
    elif broken == "extra_config":
        native["runtime_config"]["shell"] = "ignored-command"
    elif broken == "wrong_images":
        native["runtime_config"]["image_keys"].reverse()
    elif broken == "wrong_prompt":
        source.definition["robot_prompt_label"] = "Franka"
    elif broken == "unbound_dependency":
        native["runtime_config"]["diffusion_noise_bf16"] = "/external/noise.bin"
    elif broken == "nonexecutable":
        (root / "components/native/runtime/bin/dexinf").chmod(0o644)
    with pytest.raises((ArtifactError, ValueError)):
        assemble_candidate_bundle(source, result)
    assert not (root / "manifest.json").exists()
    assert not (root / "runtime").exists()
    assert not (root / "validation").exists()
    assert not list(root.glob(".bundle-stage-*"))
    assert (root / "build-logs/log.txt").read_bytes() == b"not a runtime dependency"


def test_toml_strings_are_escaped_without_dependency(components):
    if tomllib is None:
        pytest.skip("stdlib TOML roundtrip parser requires Python 3.11; writer has no dependency")
    source, result = components
    result.components["native"]["runtime_config"]["bind"] = '127.0.0.1:8000\n"quoted"'
    root = assemble_candidate_bundle(source, result)
    actual = tomllib.loads((root / "runtime/dm05.toml").read_text())
    assert actual["bind"] == '127.0.0.1:8000\n"quoted"'


def _bf16_components(source, result):
    root = Path(result.output_dir)
    result.plan = "bf16_mixed"
    native = result.components["native"]
    native["plan"] = "bf16_mixed"
    path = root / "components/vision.engine.json"
    write_json(
        path,
        {
            "schema": "dexinfer.vision.v1",
            "source_model_sha256": source.identity["model_sha256"],
            "num_images": len(source.definition["cameras"]),
            **file_record(root / "components/vision.engine"),
            "build_metadata": result.target["actual_metadata"],
        },
    )
    return path


def _thor_components(source, result, quantized):
    target = target_contract("nvidia/thor")
    target["actual_metadata"] = {
        **target["expected_metadata"],
        "cuda": "13.0",
        "tensorrt": "10.13.3.9",
    }
    result.target = target
    native = result.components["native"]
    native["target"] = target
    _bf16_components(source, result)
    if not quantized:
        return
    result.plan = native["plan"] = "thor_fp8"
    root = Path(result.output_dir) / "components/native"
    raw_config = read_json(root / "runtime/model/config.json")
    if not (source.path / "config.json").exists():
        _write(source.path, "config.json", raw_config)
    source.identity["files"]["config.json"] = file_record(source.path / "config.json")
    from dexinf.models import _effective

    source.effective_config.update(_effective(raw_config, source.definition))
    pack = _write(root, "runtime/thorFP8.dm05w", b"quantized pack")
    proof = _write(
        root,
        "runtime/thorFP8.json",
        {
            "format": "dm05_thor_fp8",
            "version": 1,
            "weight_profile_id": "dm05-thor-quantized-weights-v1",
            "suffix_length": source.definition["chunk_size"],
            "cuda_capability": [11, 0],
            "source_model_sha256": source.identity["files"]["model.safetensors"]["sha256"],
            "source_config_sha256": hash_file(source.path / "config.json"),
            "pack_sha256": hash_file(pack),
            "pack_bytes": pack.stat().st_size,
        },
    )
    for path in (pack, proof):
        native["artifacts"][path.relative_to(root).as_posix()] = {
            "path": str(path),
            **file_record(path),
        }
    native["weights_verification"] = "runtime/thorFP8.json"
    native["runtime_config"].update(thorFP8=True, thor_fp8_weight_pack="runtime/thorFP8.dm05w")


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
@pytest.mark.parametrize("quantized", [False, True])
def test_thor_bundle_selects_precision_without_overlay(components, quantized):
    source, result = components
    _thor_components(source, result, quantized)
    root = assemble_candidate_bundle(source, result)
    manifest = load_bundle(root, require_parity=False)
    assert manifest["plan"] == ("thor_fp8" if quantized else "bf16_mixed")
    assert manifest["schema_version"] == 2
    assert manifest["runtime"]["executable"] == "runtime/bin/dexinf"
    assert set(manifest["runtime"]) == {"executable", "dm05"}
    assert [p.name for p in (root / "runtime/bin").iterdir()] == ["dexinf"]
    assert manifest["effective_config"]["chunk_size"] == source.definition["chunk_size"]
    assert manifest["target"]["actual_metadata"]["compute_capability"] == [11, 0]
    assert ("weights_verification" in manifest["runtime"]["dm05"]) == quantized
    assert "thorFP8" not in manifest["runtime"]["dm05"]


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
def test_thor_reference_and_fixtures_bind_registered_prompt(components, tmp_path):
    from tools.scripts.native import validate_dm05_thor as validate

    source, result = components
    _thor_components(source, result, True)
    root = assemble_candidate_bundle(source, result)
    context = validate.bundle_context(root)
    assert context["identity"]["robot_prompt_label"] == source.definition["robot_prompt_label"]
    assert context["identity"]["native_sampling_mode"] == 0
    fixtures = {"status": "ready", "identity": dict(context["identity"]), "files": {}}
    write_json(tmp_path / "fixtures.json", fixtures)
    validate.read_fixtures(tmp_path, context)
    fixtures["identity"]["robot_prompt_label"] = "Franka"
    write_json(tmp_path / "fixtures.json", fixtures)
    with pytest.raises(ValueError, match="different bundle/configuration"):
        validate.read_fixtures(tmp_path, context)
    del fixtures["identity"]["robot_prompt_label"]
    write_json(tmp_path / "fixtures.json", fixtures)
    with pytest.raises(ValueError, match="different bundle/configuration"):
        validate.read_fixtures(tmp_path, context)
    manifest = read_json(root / "manifest.json")
    manifest["definition"]["robot_prompt_label"] = "Franka"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="prompt contract"):
        validate.bundle_context(root)


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
@pytest.mark.parametrize("operation", ["build", "optimize"])
def test_unified_cli_assembles_thor_models(components, monkeypatch, capsys, operation):
    from dexinf.cli import main

    source, result = components
    _thor_components(source, result, True)
    monkeypatch.setattr("dexinf.cli.resolve_model", lambda *args, **kwargs: source)

    def built_components(model, **options):
        assert model is source
        assert options["plan"] == "thor_fp8"
        assert options["target"]["name"] == "nvidia/thor"
        assert options["thor_quantized_weights"] == "fixture.pack"
        return result

    # External compilation is mocked; dispatch, finalization, assembly and loading are real.
    monkeypatch.setattr("dexinf.models.dm05.build._build_model", built_components)
    code = main(
        [
            operation,
            "--model",
            str(source.path),
            "--plan",
            "thor_fp8",
            "--target",
            "nvidia/thor",
            "--thor-quantized-weights",
            "fixture.pack",
            "--out",
            result.output_dir,
        ]
    )
    # A completed build succeeds even while candidate validation remains pending.
    output = capsys.readouterr()
    assert not output.err
    assert code == 0
    assert json.loads(output.out)["status"] == "candidate"
    manifest = load_bundle(result.output_dir, require_parity=False)
    assert manifest["model_id"] == source.definition["model_id"]
    assert manifest["effective_config"]["chunk_size"] == source.definition["chunk_size"]
    assert manifest["schema_version"] == 2
    assert set(manifest["runtime"]) == {"executable", "dm05"}
    assert {p.name for p in (Path(result.output_dir) / "runtime/bin").iterdir()} == {"dexinf"}


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
@pytest.mark.parametrize("broken", ["source", "views", "bytes", "target"])
def test_thor_bundle_rejects_wrong_vision_binding(components, broken):
    source, result = components
    _thor_components(source, result, True)
    path = Path(result.output_dir) / "components/vision.engine.json"
    proof = read_json(path)
    if broken == "source":
        proof["source_model_sha256"] = "f" * 64
    elif broken == "views":
        proof["num_images"] = 5
    elif broken == "bytes":
        proof["sha256"] = "f" * 64
    else:
        proof["build_metadata"]["compute_capability"] = [8, 9]
    write_json(path, proof)
    with pytest.raises(ArtifactError, match="Vision verification"):
        assemble_candidate_bundle(source, result)
    assert not (Path(result.output_dir) / "manifest.json").exists()


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
@pytest.mark.parametrize(
    "field,value",
    [
        ("source_model_sha256", "f" * 64),
        ("source_config_sha256", "f" * 64),
        ("pack_sha256", "f" * 64),
        ("pack_bytes", 0),
        ("suffix_length", 37),
        ("cuda_capability", [8, 9]),
        ("weight_profile_id", "wrong-profile"),
    ],
)
def test_thor_bundle_rejects_wrong_quantized_binding(components, field, value):
    source, result = components
    _thor_components(source, result, True)
    native = result.components["native"]
    path = Path(result.output_dir) / "components/native/runtime/thorFP8.json"
    proof = read_json(path)
    proof[field] = value
    write_json(path, proof)
    native["artifacts"]["runtime/thorFP8.json"].update(file_record(path))
    with pytest.raises(ArtifactError, match="quantized weight proof"):
        assemble_candidate_bundle(source, result)
    assert not (Path(result.output_dir) / "manifest.json").exists()


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
def test_bf16_uses_vision_provenance_without_prefix_components(components):
    source, result = components
    _bf16_components(source, result)
    root = assemble_candidate_bundle(source, result)
    manifest = load_bundle(root, require_parity=False)
    assert manifest["plan"] == "bf16_mixed"
    assert manifest["runtime"]["dm05"]["vision_verification"] == "components/vision.engine.json"
    assert "prefix_verification" not in manifest["runtime"]["dm05"]
    assert not any("prefix" in name for name in manifest["files"])
    assert read_json(root / "validation/status.json")["fixed_input"]["status"] == "pending"


@pytest.mark.parametrize("broken", ["missing", "source", "views", "target", "fp8_path"])
def test_bf16_missing_or_wrong_vision_provenance_rejected(components, broken):
    source, result = components
    path = _bf16_components(source, result)
    if broken == "missing":
        path.unlink()
    elif broken == "fp8_path":
        result.components["native"]["runtime_config"]["prefix_mlp_engine_dir"] = (
            "components/prefix_mlp_fp8"
        )
    else:
        proof = read_json(path)
        if broken == "source":
            proof["source_model_sha256"] = source.identity["files"]["model.safetensors"]["sha256"]
        elif broken == "views":
            proof["num_images"] = 3
        else:
            proof["build_metadata"]["cuda"] = "12.9"
        write_json(path, proof)
    with pytest.raises(ArtifactError):
        assemble_candidate_bundle(source, result)
    assert not (Path(result.output_dir) / "manifest.json").exists()


@pytest.mark.parametrize("components", ["dm05-robotwin2"], indirect=True)
def test_robotwin_candidate_preserves_three_view_fifty_step_contract(components):
    source, result = components
    root = assemble_candidate_bundle(source, result)
    manifest = load_bundle(root, require_parity=False)
    assert manifest["model_id"] == "dm05-robotwin2"
    config = (root / manifest["runtime"]["dm05"]["config"]).read_text()
    assert "chunk_size = 50" in config and "output_action_dim = 14" in config
    assert "add_state = true" in config


@pytest.mark.parametrize("components", ["dm05-robotwin2"], indirect=True)
def test_robotwin_candidate_rejects_libero_horizon(components):
    source, result = components
    result.components["native"]["runtime_config"]["chunk_size"] = 10
    with pytest.raises(ArtifactError, match="chunk_size"):
        assemble_candidate_bundle(source, result)


def _refresh_native_record(result, relative):
    path = Path(result.output_dir) / "components/native" / relative
    result.components["native"]["artifacts"][relative] = {
        "path": str(path),
        **file_record(path),
    }


def _student_components(source, result):
    """Construct source-bound student metadata, never simulated numerical parity."""
    import json

    source_root = source.path
    teacher = copy.deepcopy(source.identity)
    definition = copy.deepcopy(source.definition)
    definition["sampling"] = {"method": "snapflow1", "steps": 1}
    raw_config = {
        **source.effective_config,
        "sampling_mode": "snapflow1",
        "snapflow_schema_version": 2,
        "snapflow_target_time_embedding": True,
        "snapflow_target_time_init_seed": 20260805,
        "snapflow_velocity_clip": 20.0,
    }
    raw_bytes = json.dumps(raw_config, indent=3).encode() + b"\n\n"
    (source_root / "config.json").write_bytes(raw_bytes)
    for name in (
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        _write(source_root, name, b"{}" if name.endswith(".json") else b"fixture chat")
        teacher["files"][name] = file_record(source_root / name)
    teacher["files"]["config.json"] = {"sha256": "f" * 64, "size_bytes": 1}
    (source_root / "model.safetensors").write_bytes(b"fixture trained student weights")
    identity = {
        **source.identity,
        "model_sha256": "d" * 64,
        "files": {
            p.name: file_record(p) for p in source_root.iterdir() if p.name != "manifest.json"
        },
    }
    effective = {
        **raw_config,
        "dexinfer": {
            key: copy.deepcopy(definition[key])
            for key in (
                "model_id",
                "family",
                "cameras",
                "image_prompts",
                "state_dim",
                "action_dim",
                "chunk_size",
                "add_state",
                "sampling",
            )
        },
    }
    source = ResolvedModel(source_root, definition, identity, effective)
    target_keys = sorted(
        f"model.target_time_mlp.{projection}.{name}"
        for projection in ("in_proj", "out_proj")
        for name in ("weight", "bias")
    )
    package = {
        "schema_version": 1,
        "kind": "model_package",
        "variant": "snapflow1",
        "model_id": definition["model_id"],
        "parent_model_id": definition["model_id"],
        "family": "dm05",
        "definition": definition,
        "effective_config": effective,
        "source": teacher,
        "files": identity["files"],
        "distillation": {
            "method": "snapflow",
            "step": 20,
            "target_time_keys": target_keys,
            "data_manifest_digest": "e" * 64,
            "recipe": {
                "method": "snapflow",
                "precision_policy": "bf16_mixed",
                "target_time_init_seed": 20260805,
                "velocity_clip": 20.0,
            },
        },
    }
    write_json(source_root / "manifest.json", package)
    root = Path(result.output_dir)
    native_root = root / "components/native"
    for name in [name for name in identity["files"] if name != "model.safetensors"] + [
        "manifest.json"
    ]:
        shutil.copy2(source_root / name, native_root / "runtime/model" / name)
    result.source_identity = identity
    native = result.components["native"]
    native["runtime_config"].update(sampling_mode="snapflow1", diffusion_steps=1)
    native["checkpoint_manifest"] = "runtime/model/manifest.json"
    student_proof = {
        "verification": "loaded_student_target_time_weights",
        "model_sha256": identity["model_sha256"],
        "source_model_sha256": identity["files"]["model.safetensors"]["sha256"],
        "checkpoint_manifest_sha256": hash_file(source_root / "manifest.json"),
        "sampling": {"method": "snapflow1", "steps": 1},
        "chunk_size": definition["chunk_size"],
        "precision_policy": "bf16_mixed",
        "target_time": {
            key: {
                "shape": [1024, 1024] if key.endswith(".weight") else [1024],
                "dtype": "torch.bfloat16",
                "sha256": "c" * 64,
            }
            for key in target_keys
        },
    }
    student_proof_path = _write(root, "components/student-verification.json", student_proof)
    result.components["student_verification"] = {
        "path": "components/student-verification.json",
        **file_record(student_proof_path),
        "verification": student_proof,
    }
    _bf16_components(source, result)
    sidecar = {
        "format": "dm05-fastinfer-runtime-weights",
        "version": 1,
        "sampling_mode": "snapflow1",
        "prefix_mlp_backend": "bf16",
        "source_model_sha256": identity["files"]["model.safetensors"]["sha256"],
        "source_config_sha256": identity["files"]["config.json"]["sha256"],
        "source_checkpoint_manifest_sha256": hash_file(source_root / "manifest.json"),
        "pack_sha256": hash_file(native_root / "runtime/weights.dm05w"),
        "pack_bytes": (native_root / "runtime/weights.dm05w").stat().st_size,
    }
    write_json(native_root / "runtime/weights.json", sidecar)
    native["artifacts"] = {
        p.relative_to(native_root).as_posix(): {"path": str(p), **file_record(p)}
        for p in (native_root / "runtime").rglob("*")
        if p.is_file()
    }
    return source, result


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
def test_thor_validator_rejects_public_student_reference_mismatch(components):
    from tools.scripts.native import validate_dm05_thor as validate

    source, result = _student_components(*components)
    _thor_components(source, result, True)
    root = assemble_candidate_bundle(source, result)
    with pytest.raises(ValueError, match="public model_package.*native sampling mode 2"):
        validate.bundle_context(root)


@pytest.mark.parametrize("components", ["dm05-libero", "dm05-robotwin2"], indirect=True)
def test_student_bundle_preserves_package_bytes_and_student_identity(components):
    source, result = _student_components(*components)
    original = (source.path / "manifest.json").read_bytes()
    root = assemble_candidate_bundle(source, result)
    manifest = load_bundle(root, require_parity=False)
    assert manifest["variant"] == "snapflow1"
    assert manifest["source"] == source.identity
    role = manifest["runtime"]["dm05"]["checkpoint_manifest"]
    assert role == "runtime/model/manifest.json" and role in manifest["files"]
    assert (root / role).read_bytes() == original
    assert (root / "runtime/model/config.json").read_bytes() == (
        source.path / "config.json"
    ).read_bytes()
    assert "dexinfer" not in read_json(root / "runtime/model/config.json")
    assert "dexinfer" in manifest["effective_config"]
    assert read_json(root / role)["source"]["model_sha256"] != manifest["source"]["model_sha256"]
    assert not any(name.endswith(".safetensors") for name in manifest["files"])
    assert "diffusion_steps = 1" in (root / "runtime/dm05.toml").read_text()
    with pytest.raises(ArtifactError, match="parity"):
        load_bundle(root)


@pytest.mark.parametrize(
    "broken",
    [
        "missing_role",
        "unbound_manifest",
        "reserialized_manifest",
        "reserialized_config",
        "missing_metadata",
        "sidecar_teacher",
        "sidecar_manifest",
        "pack_bytes",
        "ten_steps",
    ],
)
def test_student_bundle_rejects_unbound_or_relabelled_native_components(components, broken):
    source, result = _student_components(*components)
    native = result.components["native"]
    root = Path(result.output_dir)
    if broken == "missing_role":
        native.pop("checkpoint_manifest")
    elif broken == "unbound_manifest":
        native["artifacts"].pop("runtime/model/manifest.json")
    elif broken in {"reserialized_manifest", "reserialized_config"}:
        relative = "runtime/model/" + (
            "manifest.json" if broken.endswith("manifest") else "config.json"
        )
        path = root / "components/native" / relative
        path.write_bytes(path.read_bytes() + b" ")
        _refresh_native_record(result, relative)
    elif broken == "missing_metadata":
        native["artifacts"].pop("runtime/model/tokenizer_config.json")
    elif broken == "pack_bytes":
        (root / "components/native/runtime/weights.dm05w").write_bytes(b"other packed weights")
        _refresh_native_record(result, "runtime/weights.dm05w")
    elif broken == "ten_steps":
        native["runtime_config"]["diffusion_steps"] = 10
    else:
        path = root / "components/native/runtime/weights.json"
        sidecar = read_json(path)
        key = (
            "source_model_sha256"
            if broken == "sidecar_teacher"
            else "source_checkpoint_manifest_sha256"
        )
        sidecar[key] = "f" * 64
        write_json(path, sidecar)
        _refresh_native_record(result, "runtime/weights.json")
    with pytest.raises(ArtifactError):
        assemble_candidate_bundle(source, result)
    assert not (root / "manifest.json").exists()
    assert not (root / "runtime").exists()


def test_bundle_assembler_rejects_removed_prefix_fp8_plan(components):
    source, result = components
    result.plan = result.components["native"]["plan"] = "prefix_fp8"
    with pytest.raises(ArtifactError, match="supported"):
        assemble_candidate_bundle(source, result)


@pytest.mark.parametrize("missing", [False, True])
def test_bundle_loader_requires_inventoried_student_manifest_role(components, missing):
    source, result = _student_components(*components)
    root = assemble_candidate_bundle(source, result)
    manifest = read_json(root / "manifest.json")
    if missing:
        manifest["runtime"]["dm05"].pop("checkpoint_manifest")
    else:
        manifest["runtime"]["dm05"]["checkpoint_manifest"] = "runtime/unbound.json"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="checkpoint_manifest"):
        load_bundle(root, require_parity=False)


@pytest.mark.parametrize("broken", ["missing", "source", "package", "target_tensor"])
def test_student_loader_verification_is_required_and_source_bound(components, broken):
    source, result = _student_components(*components)
    if broken == "missing":
        result.components.pop("student_verification")
    else:
        record = result.components["student_verification"]
        path = Path(result.output_dir) / record["path"]
        proof = read_json(path)
        if broken == "target_tensor":
            proof["target_time"].pop("model.target_time_mlp.in_proj.bias")
        else:
            proof["source_model_sha256" if broken == "source" else "checkpoint_manifest_sha256"] = (
                "f" * 64
            )
        write_json(path, proof)
        record.update(file_record(path), verification=proof)
    with pytest.raises(ArtifactError):
        assemble_candidate_bundle(source, result)


@pytest.mark.parametrize("broken", ["source_weights", "sidecar"])
def test_student_missing_weight_identity_or_pack_sidecar_is_rejected(components, broken):
    source, result = _student_components(*components)
    if broken == "source_weights":
        source.identity["files"].pop("model.safetensors")
    else:
        result.components["native"]["artifacts"].pop("runtime/weights.json")
    with pytest.raises(ArtifactError):
        assemble_candidate_bundle(source, result)


def test_student_verification_role_must_remain_in_bundle_inventory(components):
    source, result = _student_components(*components)
    root = assemble_candidate_bundle(source, result)
    manifest = read_json(root / "manifest.json")
    manifest["runtime"]["dm05"]["student_verification"] = "components/unbound.json"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="student_verification"):
        load_bundle(root, require_parity=False)


def test_student_teacher_observation_provenance_cannot_be_relabelled(components):
    source, result = _student_components(*components)
    root = Path(result.output_dir)
    package = read_json(source.path / "manifest.json")
    package["source"]["files"]["norm_stats.json"]["sha256"] = "f" * 64
    write_json(source.path / "manifest.json", package)
    shutil.copy2(
        source.path / "manifest.json",
        root / "components/native/runtime/model/manifest.json",
    )
    _refresh_native_record(result, "runtime/model/manifest.json")
    package_sha = hash_file(source.path / "manifest.json")
    sidecar_path = root / "components/native/runtime/weights.json"
    sidecar = read_json(sidecar_path)
    sidecar["source_checkpoint_manifest_sha256"] = package_sha
    write_json(sidecar_path, sidecar)
    _refresh_native_record(result, "runtime/weights.json")
    record = result.components["student_verification"]
    proof_path = root / record["path"]
    proof = read_json(proof_path)
    proof["checkpoint_manifest_sha256"] = package_sha
    write_json(proof_path, proof)
    record.update(file_record(proof_path), verification=proof)
    with pytest.raises(ArtifactError, match="teacher observation metadata"):
        assemble_candidate_bundle(source, result)


@pytest.mark.parametrize("operation", ["build", "optimize"])
def test_public_dm05_native_finalization_matches_declared_artifact(
    components, monkeypatch, capsys, operation
):
    """Mock native components still pass the real strict assembler and loader."""
    from dexinf import cli
    from dexinf.models.registry import get_adapter

    source, result = components
    monkeypatch.setattr(cli, "resolve_model", lambda *args, **kwargs: source)
    monkeypatch.setattr("dexinf.models.dm05.build._build_model", lambda *args, **kwargs: result)
    assert (
        cli.main(
            [
                operation,
                "--model",
                str(source.path),
                "--plan",
                result.plan,
                "--target",
                result.target["name"],
                "--out",
                result.output_dir,
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)["build"]
    capability = get_adapter("dm05").require(
        operation,
        recipe="dm05/" + result.plan,
        target=result.target["name"],
        model_id=source.model_id,
    )
    root = Path(result.output_dir)
    manifest = load_bundle(root, require_parity=False)
    assert (
        receipt["artifact_kind"]
        == capability.artifact_kind
        == manifest["kind"]
        == "execution_bundle"
    )
    assert receipt["runtime_kind"] == capability.runtime_kind == "native"
    assert read_json(root / "build-record.json") == receipt
