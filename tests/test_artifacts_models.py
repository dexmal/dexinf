import json
import shutil
from pathlib import Path

import pytest

from dexinf.artifacts import (
    ArtifactError,
    file_record,
    hash_file,
    load_bundle,
    read_json,
    runtime_command,
    runtime_environment,
    runtime_environment_name,
    verify_thor_quantized_weights,
    write_json,
)
from dexinf.models import _effective, export_model, get_definition, load_recipe, resolve_model


@pytest.mark.parametrize("chunk", [10, 37, 50])
def test_thor_quantized_proof_binds_arbitrary_suffix_geometry(tmp_path, chunk):
    pack = tmp_path / "weights.pack"
    pack.write_bytes(b"quantized")
    config = tmp_path / "config.json"
    write_json(config, {"chunk_size": chunk})
    proof = tmp_path / "weights.pack.json"
    write_json(
        proof,
        {
            "format": "dm05_thor_fp8",
            "version": 1,
            "weight_profile_id": "dm05-thor-quantized-weights-v1",
            "suffix_length": chunk,
            "cuda_capability": [11, 0],
            "source_model_sha256": "a" * 64,
            "source_config_sha256": hash_file(config),
            "pack_sha256": hash_file(pack),
            "pack_bytes": pack.stat().st_size,
        },
    )
    verify_thor_quantized_weights(
        pack, proof, source_sha256="a" * 64, config_path=config, suffix_length=chunk
    )
    with pytest.raises(ArtifactError, match="does not bind"):
        verify_thor_quantized_weights(
            pack, proof, source_sha256="a" * 64, config_path=config, suffix_length=60 - chunk
        )


def make_model(root: Path, model_id="dm05-libero"):
    root.mkdir()
    definition = get_definition(model_id)
    config = {"model_type": "dm05", "action_dim": 32, "chunk_size": 50}
    write_json(root / "config.json", config)
    for name in (
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    ):
        write_json(root / name, {})
    (root / "model.safetensors").write_bytes(b"fixture weights")
    records = {p.name: file_record(p) for p in root.iterdir()}
    write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "model_id": model_id,
            "family": "dm05",
            "variant": "base",
            "definition": definition,
            "effective_config": _effective(config, definition),
            "files": records,
            "source": {"revision": "fixture"},
        },
    )
    return root


def make_bundle(root: Path):
    root.mkdir()
    for relative in ("runtime/bin/dexinf-server", "runtime/bin/dexinf-native", "runtime/dm05.toml"):
        p = root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fixture runtime\n")
        p.chmod(0o755)
    manifest = {
        "schema_version": 1,
        "kind": "execution_bundle",
        "model_id": "dm05-libero",
        "family": "dm05",
        "variant": "base",
        "plan": "bf16_mixed",
        "source": {"model_sha256": "a" * 64},
        "target": {"name": "nvidia/rtx4090d"},
        "files": {
            p.relative_to(root).as_posix(): file_record(p) for p in root.rglob("*") if p.is_file()
        },
        "runtime": {
            "server": "runtime/bin/dexinf-server",
            "infer": "runtime/bin/dexinf-native",
            "dm05": {"config": "runtime/dm05.toml"},
        },
    }
    write_json(root / "manifest.json", manifest)
    digest = hash_file(root / "manifest.json")
    write_json(
        root / "validation/parity.json",
        {
            "schema_version": 1,
            "kind": "fixed_input_parity",
            "status": "passed",
            "bundle_sha256": digest,
            "source": {"model_sha256": "a" * 64},
            "coverage": {
                "cases": 1,
                "stages": ["normalized_actions"],
                "request_sha256": "b" * 64,
                "noise_sha256": "c" * 64,
            },
        },
    )
    write_json(
        root / "validation/status.json",
        {
            "bundle_sha256": digest,
            "fixed_input": {
                "status": "passed",
                "record": "validation/parity.json",
                "record_sha256": hash_file(root / "validation/parity.json"),
            },
        },
    )
    return root


def add_pi05_build_receipts(root, manifest):
    """Inventoried CPU receipts for the supported legacy SM89 target contract."""
    for name, record in (
        ("stage", {"target": "sm_89", "scope": "pi05-native-sm89-build-provenance"}),
        ("model", {"command": []}),
    ):
        relative = f"provenance/{name}-build.json"
        write_json(root / relative, record)
        manifest["files"][relative] = file_record(root / relative)


def test_removed_prefix_fp8_bundle_is_rejected(tmp_path):
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    manifest["plan"] = "prefix_fp8"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="Unsupported precision plan"):
        load_bundle(root, require_parity=False)


def test_legacy_runtime_environment_is_manifest_binary_specific():
    old = Path("runtime/bin/dexinfer-server")
    new = Path("runtime/bin/dexinf-server")
    assert runtime_environment_name(old, "DEXINF_PI05_TRACE") == "DEXINFER_PI05_TRACE"
    assert runtime_environment_name(new, "DEXINF_PI05_TRACE") == "DEXINF_PI05_TRACE"
    bridged = runtime_environment(old, {"DEXINF_PI05_TRACE": "/tmp/trace"})
    assert bridged["DEXINFER_PI05_TRACE"] == "/tmp/trace"
    assert "DEXINFER_PI05_TRACE" not in runtime_environment(
        new, {"DEXINF_PI05_TRACE": "/tmp/trace"}
    )
    with pytest.raises(ArtifactError, match="Conflicting"):
        runtime_environment(
            old, {"DEXINF_PI05_TRACE": "/tmp/new", "DEXINFER_PI05_TRACE": "/tmp/old"}
        )


def test_model_definitions_bind_different_horizons(tmp_path):
    libero = resolve_model(make_model(tmp_path / "l"))
    robo = resolve_model(make_model(tmp_path / "r", "dm05-robotwin2"))
    assert read_json(libero.path / "config.json")["chunk_size"] == 50
    assert libero.effective_config["chunk_size"] == 10
    assert robo.effective_config["chunk_size"] == 50
    assert libero.identity["model_sha256"] != robo.identity["model_sha256"]


@pytest.mark.parametrize(
    "model_id,label",
    [
        ("dm05-libero", "franka"),
        ("dm05-robotwin2", "Aloha RoboTwin2"),
    ],
)
@pytest.mark.parametrize("variant", ["base", "snapflow1"])
def test_dm05_prompt_label_is_bound_to_model_across_recipes(model_id, label, variant):
    from dexinf.models import _validate_definition

    definition = get_definition(model_id)
    assert definition["robot_prompt_label"] == label
    if variant == "snapflow1":
        definition["sampling"] = {"method": "snapflow1", "steps": 1}
    _validate_definition(definition, variant)
    for override in ("Franka", "", None, 123):
        with pytest.raises(ArtifactError, match="robot_prompt_label"):
            _validate_definition({**definition, "robot_prompt_label": override}, variant)


def test_legacy_dm05_package_without_prompt_label_still_resolves(tmp_path):
    root = make_model(tmp_path / "legacy")
    manifest = read_json(root / "manifest.json")
    del manifest["definition"]["robot_prompt_label"]
    write_json(root / "manifest.json", manifest)
    assert resolve_model(root).definition["model_id"] == "dm05-libero"


def test_dm05_package_cannot_override_registered_prompt_label(tmp_path):
    root = make_model(tmp_path / "changed-prompt")
    manifest = read_json(root / "manifest.json")
    manifest["definition"]["robot_prompt_label"] = "Franka"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="robot_prompt_label"):
        resolve_model(root)


def test_export_is_portable_and_detects_later_corruption(tmp_path):
    source = resolve_model(make_model(tmp_path / "source"))
    destination = export_model(source, tmp_path / "export")
    shutil.rmtree(source.path)
    loaded = resolve_model(destination)
    assert loaded.identity["model_sha256"] == source.identity["model_sha256"]
    with pytest.raises(ArtifactError, match="overwrite"):
        export_model(loaded, destination)
    (destination / "model.safetensors").write_bytes(b"different bytes")
    with pytest.raises(ArtifactError, match="content mismatch"):
        resolve_model(destination)


@pytest.mark.parametrize("variant", ["base", "snapflow1"])
def test_package_reexport_preserves_exact_manifest_provenance_and_metadata(tmp_path, variant):
    root = make_model(tmp_path / "source")
    manifest = read_json(root / "manifest.json")
    manifest["variant"] = variant
    if variant == "snapflow1":
        manifest["definition"]["sampling"] = {"method": "snapflow1", "steps": 1}
    manifest["effective_config"] = _effective(
        read_json(root / "config.json"), manifest["definition"]
    )
    manifest["parent_model_id"] = "dm05-libero"
    manifest["source"] = {"revision": "original-teacher", "model_sha256": "a" * 64}
    manifest["distillation"] = {
        "step": 20,
        "recipe": {"precision_policy": "bf16_mixed"},
        "optimizer_resume_supported": False,
    }
    metadata = root / "metadata" / "training.json"
    write_json(metadata, {"teacher_model_sha256": "a" * 64, "dataset_revision": "original-data"})
    manifest["files"]["metadata/training.json"] = file_record(metadata)
    # Preserve original formatting as well as every present/future provenance field.
    (root / "manifest.json").write_text(json.dumps(manifest, indent=3) + "\n")
    original_manifest = (root / "manifest.json").read_bytes()
    source = resolve_model(root)
    destination = export_model(source, tmp_path / "export")
    shutil.rmtree(root)
    assert (destination / "manifest.json").read_bytes() == original_manifest
    assert read_json(destination / "metadata/training.json")["dataset_revision"] == "original-data"
    assert resolve_model(destination).identity["model_sha256"] == source.identity["model_sha256"]


def test_reexport_rejects_changed_package_definition_without_publishing(tmp_path):
    root = make_model(tmp_path / "source")
    source = resolve_model(root)
    manifest = read_json(root / "manifest.json")
    manifest["variant"] = "snapflow1"
    manifest["definition"]["sampling"] = {"method": "snapflow1", "steps": 1}
    manifest["effective_config"] = _effective(
        read_json(root / "config.json"), manifest["definition"]
    )
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="changed after source resolution"):
        export_model(source, tmp_path / "export")
    assert not (tmp_path / "export").exists()
    assert not list(tmp_path.glob(".export.*"))


def test_raw_base_export_still_creates_manifest_from_resolved_source(tmp_path):
    root = make_model(tmp_path / "source")
    source = resolve_model(root)
    (root / "manifest.json").unlink()
    destination = export_model(source, tmp_path / "export")
    manifest = read_json(destination / "manifest.json")
    assert manifest["variant"] == "base"
    assert manifest["source"] == source.identity
    assert manifest["definition"] == source.definition
    assert resolve_model(destination).identity["model_sha256"] == source.identity["model_sha256"]


def test_unknown_raw_weights_cannot_inherit_directory_name(tmp_path):
    root = tmp_path / "DM05-libero"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"unknown")
    with pytest.raises(ArtifactError, match="Unregistered"):
        resolve_model(root)


def test_package_cannot_hash_unused_weights_or_ignore_prompt_override(tmp_path):
    root = make_model(tmp_path / "model")
    manifest = read_json(root / "manifest.json")
    (root / "unused.safetensors").write_bytes(b"fixture weights")
    manifest["files"]["unused.safetensors"] = manifest["files"].pop("model.safetensors")
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="loader's model.safetensors"):
        resolve_model(root)
    manifest["files"]["model.safetensors"] = manifest["files"].pop("unused.safetensors")
    (root / "unused.safetensors").unlink()
    write_json(root / "manifest.json", manifest)
    (root / "chat_template.jinja").write_text("unbound prompt override")
    with pytest.raises(ArtifactError, match="Loader-visible asset"):
        resolve_model(root)


def test_cannot_change_registered_camera_or_sampling_semantics(tmp_path):
    root = make_model(tmp_path / "model")
    manifest = read_json(root / "manifest.json")
    manifest["definition"]["cameras"].reverse()
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="cameras"):
        resolve_model(root)


def test_bundle_requires_current_parity_and_inventoried_binary(tmp_path):
    root = make_bundle(tmp_path / "bundle")
    assert load_bundle(root)["model_id"] == "dm05-libero"
    manifest = read_json(root / "manifest.json")
    manifest["target"]["cuda"] = "other"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="another bundle"):
        load_bundle(root)
    assert load_bundle(root, require_parity=False)
    (root / "runtime/bin/dexinf-server").write_bytes(b"modified runtime")
    with pytest.raises(ArtifactError, match="content mismatch"):
        load_bundle(root, require_parity=False)


def test_legacy_bundle_runtime_paths_remain_manifest_driven(tmp_path):
    """The namespace rename must not invalidate an already published bundle."""
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    for role in ("server", "infer"):
        current = manifest["runtime"][role]
        legacy = current.replace("dexinf-", "dexinfer-")
        (root / current).rename(root / legacy)
        manifest["files"][legacy] = file_record(root / legacy)
        del manifest["files"][current]
        manifest["runtime"][role] = legacy
    write_json(root / "manifest.json", manifest)
    loaded = load_bundle(root, require_parity=False)
    assert loaded["runtime"]["server"] == "runtime/bin/dexinfer-server"
    assert loaded["runtime"]["infer"] == "runtime/bin/dexinfer-native"


def test_pi05_execution_bundle_uses_shared_cli_contract(tmp_path):
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    manifest.update(family="pi05", model_id="pi05-libero", plan="bf16_device_kv_full_graph")
    manifest["target"]["compute_capability"] = "8.9"
    add_pi05_build_receipts(root, manifest)
    del manifest["runtime"]["dm05"]
    roles = {
        role: f"pi05/{role}"
        for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest")
    }
    for path in roles.values():
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_bytes(b"fixture")
        manifest["files"][path] = file_record(root / path)
    manifest["runtime"]["pi05"] = roles
    write_json(root / "manifest.json", manifest)
    assert load_bundle(root, require_parity=False)["family"] == "pi05"
    # Passing DM05 parity must not transfer to a different model/runtime bundle.
    with pytest.raises(ArtifactError, match="another bundle"):
        load_bundle(root)
    del roles["tokenizer"]
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="PI0.5 tokenizer"):
        load_bundle(root, require_parity=False)
    roles["tokenizer"] = "pi05/tokenizer"
    manifest["variant"] = "snapflow1"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="variant/sampling"):
        load_bundle(root, require_parity=False)
    manifest["runtime"]["pi05"]["sampling"] = {
        "schema_version": 1,
        "mode": "snapflow1",
        "diffusion_steps": 1,
        "current_time": 1.0,
        "target_time": 0.0,
        "velocity_clip": 20.0,
        "internal_action_dim": 32,
        "update": "fp32_clamp_then_subtract",
    }
    for role in ("checkpoint_manifest", "student_verification"):
        path = f"provenance/{role}.json"
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_bytes(role.encode())
        manifest["files"][path] = file_record(root / path)
        manifest["runtime"]["pi05"][role] = path
    write_json(root / "manifest.json", manifest)
    assert load_bundle(root, require_parity=False)["variant"] == "snapflow1"
    manifest["runtime"]["pi05"]["sampling"]["velocity_clip"] = None
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="sampling contract"):
        load_bundle(root, require_parity=False)


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_pi05_execution_bundle_accepts_explicit_raw_euler_steps(tmp_path, steps):
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    manifest.update(
        family="pi05", model_id="pi05-libero", variant="base", plan="bf16_device_kv_full_graph"
    )
    manifest["target"]["compute_capability"] = "8.9"
    add_pi05_build_receipts(root, manifest)
    del manifest["runtime"]["dm05"]
    roles = {
        role: f"pi05/{role}"
        for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest")
    }
    for path in roles.values():
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_bytes(b"fixture")
        manifest["files"][path] = file_record(root / path)
    roles["sampling"] = {
        "schema_version": 1,
        "mode": "raw_euler_steps",
        "diffusion_steps": steps,
        "current_time": 1.0,
        "target_time": None,
        "velocity_clip": None,
        "internal_action_dim": 32,
        "update": "fp32_separate_mul_add",
    }
    manifest["runtime"]["pi05"] = roles
    write_json(root / "manifest.json", manifest)
    assert (
        load_bundle(root, require_parity=False)["runtime"]["pi05"]["sampling"] == roles["sampling"]
    )

    for invalid in (0, 11, 2.0, True):
        roles["sampling"]["diffusion_steps"] = invalid
        write_json(root / "manifest.json", manifest)
        with pytest.raises(ArtifactError, match="sampling contract"):
            load_bundle(root, require_parity=False)


def test_manifest_traversal_symlink_and_duplicate_keys_rejected(tmp_path):
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    escaped = tmp_path / "outside"
    escaped.write_bytes(b"outside")
    manifest["files"]["../outside"] = file_record(escaped)
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="relative"):
        load_bundle(root, require_parity=False)
    del manifest["files"]["../outside"]
    (root / "link").symlink_to(escaped)
    manifest["files"]["link"] = file_record(escaped)
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="symlink"):
        load_bundle(root, require_parity=False)
    (root / "manifest.json").write_text('{"kind":"a","kind":"b"}')
    with pytest.raises(ArtifactError, match="Duplicate"):
        read_json(root / "manifest.json")


def test_recipes_load_without_checkout_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_recipe("dm05-libero/snapflow")["teacher_policy"] == "online_self"
    with pytest.raises(ArtifactError, match="Unknown recipe"):
        load_recipe("dm05-robotwin2/prefix-fp8")


def test_v2_bundle_has_one_command_and_requires_fresh_parity(tmp_path):
    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    assert runtime_command(root, manifest, "serve") == [str(root / "runtime/bin/dexinf-server")]
    assert runtime_command(root, manifest, "infer") == [
        str(root / "runtime/bin/dexinf-native"),
        "infer",
    ]
    (root / "runtime/bin/dexinf-server").rename(root / "runtime/bin/dexinf")
    (root / "runtime/bin/dexinf-native").unlink()
    manifest["schema_version"] = 2
    manifest["runtime"] = {"executable": "runtime/bin/dexinf", "dm05": manifest["runtime"]["dm05"]}
    manifest["files"].pop("runtime/bin/dexinf-server")
    manifest["files"].pop("runtime/bin/dexinf-native")
    manifest["files"]["runtime/bin/dexinf"] = file_record(root / "runtime/bin/dexinf")
    write_json(root / "manifest.json", manifest)
    assert load_bundle(root, require_parity=False)["schema_version"] == 2
    for command in ("serve", "infer"):
        assert runtime_command(root, manifest, command) == [
            str(root / "runtime/bin/dexinf"),
            command,
        ]
    with pytest.raises(ArtifactError):
        load_bundle(root)  # The old parity record cannot attest the rebuilt bundle.
    manifest["runtime"]["server"] = "runtime/bin/dexinf"
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="one runtime executable"):
        load_bundle(root, require_parity=False)
    manifest["runtime"].pop("server")
    write_json(root / "manifest.json", manifest)
    (root / "runtime/bin/dexinf").write_bytes(b"changed binary")
    with pytest.raises(ArtifactError, match="content mismatch"):
        load_bundle(root, require_parity=False)
