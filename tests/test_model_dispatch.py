"""Behavior at source/build/artifact boundaries, without loading a GPU runtime."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from dexinf import cli
from dexinf.artifacts import ArtifactError, file_record, load_bundle, read_json, write_json
from dexinf.build import build_model
from dexinf.build.contracts import BuildResult
from dexinf.models import definitions, resolve_model
from dexinf.models.registry import (
    BUILTINS,
    Capability,
    ModelAdapter,
    Recipe,
    capabilities,
    get_adapter,
)
from dexinf.models.types import ResolvedModel
from dexinf.targets import target_contract, target_identity
from test_artifacts_models import make_bundle, make_model


@pytest.fixture
def third_family(monkeypatch):
    module = ModuleType("fixture_model_adapter")
    seen = []
    definition = {
        "family": "fixture",
        "model_id": "fixture-task",
        "variant": "distilled_v2",
        "hf_repo": None,
        "revision": "fixture",
        "cameras": [],
        "state_dim": 2,
        "action_dim": 2,
        "chunk_size": 1,
    }
    module.definitions = lambda: [definition]

    def resolve(path, **kwargs):
        seen.append("resolve")
        package = kwargs["package"]
        from dexinf.artifacts import canonical_digest, validate_files

        validate_files(path, package["files"])
        return ResolvedModel(
            path,
            definition,
            {"files": package["files"], "model_sha256": canonical_digest(package["files"])},
            {},
            variant=definition["variant"],
        )

    def selection(request):
        return {
            "model_id": request.source.model_id,
            "variant": request.source.definition["variant"],
            "sampling_mode": "fixture_predictor",
        }

    def register(parser):
        parser.add_argument("--fixture-scale", type=int)

    def build(request, context):
        seen.append(("build", request.options, context.device))
        assert request.options == {"fixture_scale": 7}
        assert context.dry_run
        return BuildResult(
            "planned", str(request.out), "simple", request.target, request.source.identity
        )

    def validate(root, manifest):
        seen.append("bundle")
        if manifest["variant"] != "distilled_v2" or manifest["plan"] != "simple":
            raise ArtifactError("Fixture execution contract differs")

    module.resolve, module.selection, module.register, module.build, module.validate = (
        resolve,
        selection,
        register,
        build,
        validate,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    adapter = ModelAdapter(
        family="fixture",
        handlers={
            key: f"fixture_model_adapter:{value}"
            for key, value in {
                "definitions": "definitions",
                "resolve": "resolve",
                "build_selection": "selection",
                "register_build_arguments": "register",
                "build": "build",
                "validate_bundle": "validate",
            }.items()
        },
        recipes=(Recipe("fixture/simple", "simple", "CPU fixture dispatcher only"),),
        capabilities=(
            Capability(
                "optimize",
                "fixture/simple",
                ("nvidia/rtx4090d",),
                ("fixture-task",),
                variants=("distilled_v2",),
                sampling_modes=("fixture_predictor",),
                artifact_kind="fixture-components",
                runtime_kind=None,
            ),
        ),
        build_options=("fixture_scale",),
        source_formats=("fixture-package",),
    )
    monkeypatch.setitem(BUILTINS, "fixture", adapter)
    return definition, seen


def test_third_family_registers_its_own_options_and_runs_the_public_pipeline(
    third_family, tmp_path, capsys
):
    definition, seen = third_family
    assert definition in definitions()
    root = tmp_path / "source"
    root.mkdir()
    # Conventional filenames do not force a declared third family into DM05.
    (root / "model.safetensors").write_bytes(b"fixture payload")
    write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "family": "fixture",
            "model_id": "fixture-task",
            "definition": definition,
            "effective_config": {},
            "files": {"model.safetensors": file_record(root / "model.safetensors")},
        },
    )
    assert resolve_model(root).definition == definition
    assert (
        cli.main(
            [
                "optimize",
                "--model",
                str(root),
                "--plan",
                "simple",
                "--target",
                "nvidia/rtx4090d",
                "--out",
                str(tmp_path / "out"),
                "--fixture-scale",
                "7",
                "--dry-run",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["family"] == "fixture" and result["recipe_id"] == "fixture/simple"
    assert result["runtime_kind"] is None and result["artifact_kind"] == "fixture-components"
    assert "opendm_revision" not in result
    assert not (tmp_path / "out").exists()
    bundle = make_bundle(tmp_path / "bundle")
    manifest = read_json(bundle / "manifest.json")
    manifest.update(
        family="fixture", model_id="fixture-task", variant="distilled_v2", plan="simple"
    )
    write_json(bundle / "manifest.json", manifest)
    assert load_bundle(bundle, require_parity=False)["family"] == "fixture"
    assert seen == ["resolve", "resolve", ("build", {"fixture_scale": 7}, None), "bundle"]
    manifest["variant"] = "base"
    write_json(bundle / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="Fixture execution"):
        load_bundle(bundle, require_parity=False)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--pi05-auto-build"],
        ["--pi05-build-device", "cuda:3"],
        ["--pi05-prefix-tokens", "968"],
        ["--pi05-nvcc", "nvcc"],
        ["--pi05-cxx", "g++"],
        ["--pi05-cargo", "cargo"],
        ["--pi05-cargo-offline"],
        ["--openpi-source", "unused"],
        ["--pi05-lerobot-source", "unused"],
        ["--pi05-scratch-dir", "unused"],
        ["--pi05-builder-image", "unused"],
    ],
)
def test_foreign_explicit_options_fail_before_source_resolution(arguments, tmp_path, monkeypatch):
    root = make_model(tmp_path / "source")
    monkeypatch.setattr(
        cli, "resolve_model", lambda *a, **k: pytest.fail("resolved foreign request")
    )
    args = cli.parser().parse_args(
        [
            "optimize",
            "--model",
            str(root),
            "--plan",
            "bf16_mixed",
            "--target",
            "nvidia/rtx4090d",
            "--out",
            str(tmp_path / "out"),
            "--dry-run",
            *arguments,
        ]
    )
    with pytest.raises(ValueError, match="incompatible options"):
        cli._run(args)
    assert not (tmp_path / "out").exists()


def test_target_identity_does_not_grant_a_build_capability(tmp_path, monkeypatch):
    source = resolve_model(make_model(tmp_path / "source"))
    assert target_identity("nvidia/h200").compute_capability == (9, 0)
    assert target_contract("nvidia/h200")["name"] == "nvidia/h200"
    monkeypatch.setattr(
        "dexinf.models.dm05.build._build_model",
        lambda *a, **k: pytest.fail("started unsupported build"),
    )
    for dry_run in (False, True):
        with pytest.raises(ArtifactError, match="does not implement"):
            build_model(
                source,
                plan="bf16_mixed",
                target="nvidia/h200",
                out=tmp_path / "out",
                dry_run=dry_run,
            )
    assert not (tmp_path / "out").exists()
    for family in ("dm05", "pi05"):
        assert get_adapter(family).recipe("thor_fp8").id == f"{family}/thor_fp8"
    with pytest.raises(ArtifactError, match="does not implement"):
        get_adapter("pi05").require(
            "optimize", model_id="pi05-libero", recipe="thor_fp8", target="nvidia/rtx4090d"
        )
    with pytest.raises(ValueError, match="Conflicting"):
        target_contract({"name": "nvidia/rtx4090d", "target": "nvidia/rtx4090"})


def test_missing_pi05_marker_and_conflicting_family_fail_as_artifact_errors(tmp_path):
    from dexinf.models import get_definition

    root = tmp_path / "pi05"
    root.mkdir()
    write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "family": "pi05",
            "model_id": "pi05-libero",
            "definition": get_definition("pi05-libero"),
            "files": {},
            "effective_config": {},
        },
    )
    with pytest.raises(ArtifactError, match="source-manifest"):
        resolve_model(root)
    other = make_model(tmp_path / "dm05")
    write_json(other / "dexinfer-source-manifest.json", {})
    with pytest.raises(ArtifactError, match="conflicts"):
        resolve_model(other)


def test_pi05_build_device_reaches_existing_consumer_and_does_not_change_target(
    tmp_path, monkeypatch
):
    from dexinf.models.pi05 import upstream

    source = SimpleNamespace(
        definition={"family": "pi05", "model_id": "pi05-libero"},
        model_id="pi05-libero",
        path=tmp_path,
    )
    seen = []
    monkeypatch.setattr(upstream, "verify_lerobot", lambda _: None)

    def child(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(
            returncode=0,
            stderr="",
            stdout=json.dumps(
                {
                    "runtime": "pi05-rust-libtorch",
                    "content_sha256": "a" * 64,
                    "effective_weight_sha256": "b" * 64,
                }
            ),
        )

    monkeypatch.setattr("dexinf.build.process.run_build", child)
    options = dict(
        pi05_auto_build=True,
        openpi_source=str(tmp_path),
        pi05_lerobot_source=str(tmp_path),
        runtime_source=str(tmp_path),
        pi05_sentencepiece_source=str(tmp_path),
        pi05_libjpeg_source=str(tmp_path),
    )
    result = build_model(
        source,
        operation="optimize",
        plan="bf16_mixed",
        target="nvidia/rtx4090d",
        out=tmp_path / "bundle",
        build_device="cuda:3",
        **options,
    )
    assert seen[0][seen[0].index("--device") + 1] == "cuda:3"
    assert (
        result["recipe_id"] == "pi05/bf16_mixed" and result["artifact_kind"] == "execution_bundle"
    )
    with pytest.raises(ValueError, match="Conflicting"):
        build_model(
            source,
            operation="optimize",
            plan="bf16_mixed",
            target="nvidia/rtx4090d",
            out=tmp_path / "bundle",
            build_device="cuda:3",
            pi05_build_device="cuda:2",
            **options,
        )
    dm05 = resolve_model(make_model(tmp_path / "dm05"))
    with pytest.raises(ValueError, match="does not implement explicit build device"):
        build_model(
            dm05,
            plan="bf16_mixed",
            target="nvidia/rtx4090d",
            out=tmp_path / "out",
            build_device="cuda:3",
        )


def test_capabilities_are_torch_free_and_training_is_independent():
    command = [
        sys.executable,
        "-c",
        "from dexinf.cli import main; import sys; "
        "main(['models', '--capabilities']); assert 'torch' not in sys.modules",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    records = json.loads(result.stdout)
    assert any(item["name"] == "nvidia/thor" for item in records["targets"])
    thor_operations = [
        (item["family"], row)
        for item in records["models"]
        for row in item["operations"]
        if "nvidia/thor" in row["targets"]
    ]
    assert thor_operations
    assert {(family, row["recipe"]) for family, row in thor_operations} == {
        (family, f"{family}/{recipe}")
        for family in ("dm05", "pi05")
        for recipe in ("bf16_mixed", "thor_fp8")
    }
    for family, row in thor_operations:
        if family == "dm05":
            assert row["artifact_kind"] == "execution_bundle" and row["runtime_kind"] == "native"
        elif row["operation"] in ("optimize", "inspect-bundle"):
            assert row["artifact_kind"] == "execution_bundle" and row["runtime_kind"] == "native"
        else:
            assert row["operation"] == "build-native-stages"
            assert row["artifact_kind"] == "pi05-native-stages" and row["runtime_kind"] is None
    with pytest.raises(ArtifactError, match="does not implement distill"):
        get_adapter("pi05").require("distill", model_id="pi05-libero")


def test_effective_sampling_conflict_fails_before_build_worker(tmp_path, monkeypatch):
    source = resolve_model(make_model(tmp_path / "source"))
    source.effective_config["diffusion_steps"] = 1
    monkeypatch.setattr(
        "dexinf.models.dm05.build.resolve_source", lambda _: pytest.fail("worker source accessed")
    )
    with pytest.raises(ValueError, match="Effective sampling"):
        build_model(source, plan="bf16_mixed", target="nvidia/rtx4090d", out=tmp_path / "out")


def hopper_bundle(root):
    from dexinf.models.pi05.native_contract import STAGES, GEOMETRY_SOURCES

    make_bundle(root)
    manifest = read_json(root / "manifest.json")
    manifest.update(
        family="pi05",
        model_id="pi05-libero",
        plan="bf16_device_kv_full_graph",
        target={"name": "nvidia/h100", "compute_capability": "9.0"},
    )

    def add(name, payload):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        manifest["files"][name] = file_record(path)
        return manifest["files"][name]

    roles = {
        role: f"pi05/{role}"
        for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest")
    }
    for path in roles.values():
        add(path, b"fixture")
    manifest["runtime"]["pi05"] = roles
    contract = target_identity("nvidia/h100").stage_contract()
    libraries = {}
    for name, source, symbol, _ in STAGES:
        record = add("runtime/lib/" + name, name.encode())
        libraries[name] = {
            **record,
            "source": source,
            "source_sha256": "a" * 64,
            "required_symbol": symbol,
            "command": ["nvcc", "-gencode=arch=compute_90,code=sm_90", "-DPI05_PREFIX_TOKENS=968"],
        }
        if source in GEOMETRY_SOURCES:
            libraries[name]["geometry_dependencies"] = {
                "prefix_tokens": 968,
                "prefix_geometry_header_sha256": "b" * 64,
            }
    stage = {
        "schema_version": 1,
        "target": "sm_90",
        "target_contract": contract,
        "scope": "pi05-native-sm90-build-provenance",
        "libraries": libraries,
        "geometry": {
            "prefix_tokens": 968,
            "compiler_definition": "PI05_PREFIX_TOKENS=968",
            "header": "prefix_geometry.h",
            "header_sha256": "b" * 64,
            "dependent_sources": sorted(GEOMETRY_SOURCES),
        },
    }
    stage_record = add("provenance/stage-build.json", json.dumps(stage).encode())
    model_record = add("runtime/lib/libpi05-model-libtorch.so", b"fixture model")
    model = {
        "target": "sm_90",
        "target_contract": contract,
        "command": [
            "g++",
            "-DPI05_CUDA_ARCH_MAJOR=9",
            "-DPI05_CUDA_ARCH_MINOR=0",
            '-DPI05_CUDA_PRODUCT="H100"',
        ],
        "stage_library_sha256": {name: row["sha256"] for name, row in libraries.items()},
        "stage_build_manifest_sha256": stage_record["sha256"],
        "library_sha256": model_record["sha256"],
    }
    add("provenance/model-build.json", json.dumps(model).encode())
    write_json(root / "manifest.json", manifest)
    return manifest


def test_hopper_artifact_read_does_not_enable_public_build(tmp_path):
    manifest = hopper_bundle(tmp_path / "bundle")
    assert load_bundle(tmp_path / "bundle", require_parity=False)["target"] == manifest["target"]
    with pytest.raises(ArtifactError, match="does not implement optimize"):
        get_adapter("pi05").require(
            "optimize",
            recipe="pi05/bf16_mixed",
            target="nvidia/h100",
            model_id="pi05-libero",
            variant="base",
        )


@pytest.mark.parametrize("field", ["product", "compiler", "stage_hash", "library_hash"])
def test_hopper_read_requires_product_compiler_and_library_binding(tmp_path, field):
    root = tmp_path / "bundle"
    manifest = hopper_bundle(root)
    path = root / "provenance/model-build.json"
    model = read_json(path)
    if field == "product":
        model["target_contract"]["name"] = "nvidia/h200"
    elif field == "compiler":
        model["command"].pop()
    elif field == "stage_hash":
        model["stage_build_manifest_sha256"] = "0" * 64
    else:
        model["library_sha256"] = "0" * 64
    write_json(path, model)
    manifest["files"]["provenance/model-build.json"] = file_record(path)
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="provenance|compiler|inventoried"):
        load_bundle(root, require_parity=False)


def test_native_execution_loader_never_accepts_a_python_candidate(tmp_path):
    root = tmp_path / "candidate"
    root.mkdir()
    write_json(
        root / "manifest.json",
        {
            "format": "pi05-native-candidate-bundle",
            "family": "pi05",
            "target": {"name": "nvidia/thor"},
            "runnable": True,
        },
    )
    with pytest.raises(ArtifactError, match="execution_bundle"):
        load_bundle(root, require_parity=False)


def test_stage_only_operation_does_not_route_through_public_execution_builder(
    tmp_path, monkeypatch
):
    source = SimpleNamespace(definition={"family": "pi05", "model_id": "pi05-libero"})
    monkeypatch.setattr(
        "dexinf.models.pi05.build.build_request", lambda *a, **k: pytest.fail("wrong builder")
    )
    with pytest.raises(ValueError, match="declared entry point"):
        build_model(
            source,
            operation="build-native-stages",
            plan="bf16_mixed",
            target="nvidia/h100",
            out=tmp_path / "stages",
            dry_run=True,
        )


def test_pi05_target_receipt_error_is_not_a_missing_runtime_keyerror(tmp_path):
    root = tmp_path / "bundle"
    manifest = hopper_bundle(root)
    del manifest["runtime"]["pi05"]
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="Missing PI0.5 runtime contract"):
        load_bundle(root, require_parity=False)


def test_source_snapshot_contains_the_shared_target_catalog(tmp_path):
    from dexinf.artifacts import hash_file
    from dexinf.models.pi05.building.auto_build_rust import snapshot_workspace

    source = Path(__file__).resolve().parents[1]
    inventory = snapshot_workspace(source, tmp_path / "snapshot")
    assert inventory["dexinf/targets.json"] == hash_file(source / "dexinf/targets.json")
    assert (tmp_path / "snapshot/dexinf/targets.json").read_bytes() == (
        source / "dexinf/targets.json"
    ).read_bytes()
    assert "tests/fixtures/target_identity_contract.json" in inventory
    assert "tests/fixtures/pi05_build_target_contract.json" in inventory


@pytest.mark.parametrize("has_assembly_hook", [False, True])
def test_non_dry_run_third_family_keeps_its_candidate_artifact_kind(
    third_family, tmp_path, monkeypatch, capsys, has_assembly_hook
):
    from dataclasses import replace

    definition, _ = third_family
    module = sys.modules["fixture_model_adapter"]
    root = tmp_path / "source"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"CPU fixture weights")
    write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "family": "fixture",
            "model_id": "fixture-task",
            "definition": definition,
            "effective_config": {},
            "files": {"model.safetensors": file_record(root / "model.safetensors")},
        },
    )

    def build_candidate(request, context):
        assert not context.dry_run
        out = Path(request.out)
        out.mkdir()
        write_json(out / "candidate.json", {"kind": "python_candidate", "runtime": "python_ctypes"})
        return BuildResult(
            "candidate",
            str(out),
            request.recipe,
            request.target,
            request.source.identity,
            components={"native": {"status": "candidate"}},
            artifact_kind="python_candidate",
            runtime_kind="python_ctypes",
            pending=["fixed_input_parity"],
        )

    monkeypatch.setattr(module, "build", build_candidate)
    adapter = get_adapter("fixture")
    adapter = replace(
        adapter,
        handlers=dict(adapter.handlers),
        capabilities=tuple(
            replace(capability, artifact_kind="python_candidate", runtime_kind="python_ctypes")
            for capability in adapter.capabilities
        ),
    )
    if has_assembly_hook:
        module.assemble = lambda *a, **k: pytest.fail(
            "Generic CLI inferred bundle assembly from a native component"
        )
        adapter.handlers["assemble_bundle"] = "fixture_model_adapter:assemble"
    monkeypatch.setitem(BUILTINS, "fixture", adapter)
    out = tmp_path / "candidate"
    assert (
        cli.main(
            [
                "optimize",
                "--model",
                str(root),
                "--plan",
                "simple",
                "--target",
                "nvidia/rtx4090d",
                "--out",
                str(out),
                "--fixture-scale",
                "7",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "candidate"
    assert receipt["artifact_kind"] == "python_candidate"
    assert receipt["runtime_kind"] == "python_ctypes"
    assert receipt["pending"] == ["fixed_input_parity"]
    assert read_json(out / "candidate.json") == {
        "kind": "python_candidate",
        "runtime": "python_ctypes",
    }
    assert not (out / "manifest.json").exists()
    assert not (out / "build-record.json").exists()


@pytest.mark.parametrize("operation", ["build", "optimize"])
def test_dm05_owns_native_bundle_finalization(tmp_path, monkeypatch, capsys, operation):
    root = make_model(tmp_path / "source")
    out = tmp_path / "bundle"
    assembled = []

    def build_components(source, **kwargs):
        return BuildResult(
            "candidate",
            str(out),
            "bf16_mixed",
            target_contract("nvidia/rtx4090d"),
            source.identity,
            components={"native": {"status": "candidate"}},
            pending=["execution_bundle_assembly", "fixed_input_parity"],
        )

    def assemble(source, result):
        assembled.append((source.model_id, result.artifact_kind))
        out.mkdir()
        return out

    monkeypatch.setattr("dexinf.models.dm05.build._build_model", build_components)
    monkeypatch.setattr("dexinf.models.dm05.bundle.assemble_candidate_bundle", assemble)
    assert (
        cli.main(
            [
                operation,
                "--model",
                str(root),
                "--plan",
                "bf16_mixed",
                "--target",
                "nvidia/rtx4090d",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert assembled == [("dm05-libero", "build_components")]
    assert receipt["build"]["artifact_kind"] == "execution_bundle"
    capability = get_adapter("dm05").require(
        operation, recipe="dm05/bf16_mixed", target="nvidia/rtx4090d", model_id="dm05-libero"
    )
    assert receipt["build"]["artifact_kind"] == capability.artifact_kind
    assert receipt["build"]["runtime_kind"] == "native"
    assert receipt["build"]["pending"] == ["fixed_input_parity"]
    assert read_json(out / "build-record.json") == receipt["build"]


@pytest.mark.parametrize("operation", ["build", "optimize"])
def test_regular_4090_capability_cannot_finalize_a_native_bundle(tmp_path, monkeypatch, operation):
    from dexinf.build.contracts import BuildContext, BuildError, BuildRequest
    from dexinf.models.dm05.build import finalize_build

    source = resolve_model(make_model(tmp_path / "source"))
    target = target_contract("nvidia/rtx4090")
    request = BuildRequest(source, "dm05", operation, "bf16_mixed", target, tmp_path / "out")
    result = BuildResult(
        "candidate",
        str(request.out),
        "bf16_mixed",
        target,
        source.identity,
        artifact_kind="build_components",
        components={"native": {"status": "candidate"}},
    )
    monkeypatch.setattr(
        "dexinf.models.dm05.bundle.assemble_candidate_bundle",
        lambda *args: pytest.fail("undeclared native assembly"),
    )
    with pytest.raises(BuildError, match="does not declare native execution"):
        finalize_build(request, BuildContext(), result)
    assert result.artifact_kind == "build_components"
    assert not Path(request.out).exists()


@pytest.mark.parametrize(
    "model_id", ["dm05flash-libero", "dm05flash-robotwin2", "unregistered-dm05"]
)
def test_dm05_execution_inspection_requires_a_registered_model(tmp_path, model_id):
    from dexinf.artifacts import validate_files

    root = make_bundle(tmp_path / "bundle")
    manifest = read_json(root / "manifest.json")
    manifest["model_id"] = model_id
    write_json(root / "manifest.json", manifest)
    # General JSON/inventory auditing remains possible for historical blobs.
    validate_files(root, read_json(root / "manifest.json")["files"])
    with pytest.raises(ArtifactError, match="does not implement inspect-bundle"):
        load_bundle(root, require_parity=False)
