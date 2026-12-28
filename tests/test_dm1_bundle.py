"""Validate DM1 registration and packaging without copying a real checkpoint."""

import hashlib
import shutil
import subprocess
import sys

import pytest

from dexinf.artifacts import (
    ArtifactError,
    file_record,
    hash_file,
    load_bundle,
    read_json,
    write_json,
)
from dexinf.build import build_model
from dexinf.cli import parser
from dexinf.models import definitions, export_model, resolve_model
from dexinf.models.dm1 import checkpoint, parity
from dexinf.models.dm1.source import MODEL_ID, MODEL_TYPE


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "checkpoint-6000"
    root.mkdir()
    write_json(root / "config.json", {"model_type": MODEL_TYPE, "chunk_size": 50, "action_dim": 64})
    release = checkpoint.CHECKPOINTS[MODEL_ID]
    for name in release["metadata"]:
        if name != "config.json":
            (root / name).write_text("{}")
        monkeypatch.setitem(
            release["metadata"], name, hashlib.sha256((root / name).read_bytes()).hexdigest()
        )
    header = b'{"example":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}'
    weights = root / "model.safetensors"
    weights.write_bytes(len(header).to_bytes(8, "little") + header + b"data")
    monkeypatch.setitem(release, "weights_sha256", hashlib.sha256(weights.read_bytes()).hexdigest())
    monkeypatch.setenv("DEXINF_DM1_CHECKPOINT", str(root))
    return root


@pytest.fixture(scope="session")
def runtime(tmp_path_factory):
    out = tmp_path_factory.mktemp("dm1-bin") / "dexinf"
    subprocess.run(
        ["cc", "-x", "c", "-", "-o", str(out)],
        input=b'const char names[] = "dexinf_dm1_abi_version_v1\\0dexinf_dm1_create_v1\\0"'
        b'"dexinf_dm1_infer_v1\\0dexinf_dm1_destroy_v1"; int main(void) { return 0; }',
        check=True,
    )
    return out


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    out = tmp_path_factory.mktemp("dm1-library") / "libdexinf_dm1.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(out)],
        input=b"unsigned dexinf_dm1_abi_version_v1(void) { return 1; }"
        b"void dexinf_dm1_create_v1(void) {} void dexinf_dm1_infer_v1(void) {}"
        b"void dexinf_dm1_destroy_v1(void) {}",
        check=True,
    )
    return out


def test_registered_model_defaults_to_6000(inputs, tmp_path):
    root = inputs
    assert [m["model_id"] for m in definitions() if m["family"] == "dm1"] == [
        MODEL_ID,
        "dm1-3view-120k",
    ]
    model = resolve_model(MODEL_ID)
    assert model.path == root
    package = export_model(model, tmp_path / "external")
    assert not (package / "model.safetensors").exists()
    assert resolve_model(package).identity["external_weights"] == model.identity["external_weights"]


def test_legacy_dm1_identity_remains_distinct(inputs, tmp_path, monkeypatch):
    legacy_id = "dm1-3view-120k"
    legacy = tmp_path / "checkpoint-120000"
    shutil.copytree(inputs, legacy)
    config = legacy / "config.json"
    write_json(config, {**read_json(config), "legacy": True})
    weights = legacy / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-4] + b"old!")
    release = checkpoint.CHECKPOINTS[legacy_id]
    for name in release["metadata"]:
        monkeypatch.setitem(release["metadata"], name, hash_file(legacy / name))
    monkeypatch.setitem(release, "weights_sha256", hash_file(weights))

    assert resolve_model(legacy).model_id == legacy_id
    assert resolve_model(inputs).model_id == MODEL_ID
    with pytest.raises(ArtifactError, match="registered model ID"):
        resolve_model(legacy_id)
    monkeypatch.setenv("DEXINF_DM1_CHECKPOINT", str(legacy))
    assert resolve_model(legacy_id).path == legacy
    with pytest.raises(ArtifactError, match="registered model ID"):
        resolve_model(MODEL_ID)
    shutil.copyfile(inputs / weights.name, weights)
    with pytest.raises(ArtifactError, match="checkpoint-120000: model.safetensors differs"):
        resolve_model(legacy)


def test_public_checkpoint_requires_one_complete_metadata_set(inputs, monkeypatch):
    release = checkpoint.CHECKPOINTS[MODEL_ID]
    original = {name: {"sha256": digest} for name, digest in release["metadata"].items()}
    public = {**release["metadata"], "config.json": "a" * 64, "norm_stats.json": "b" * 64}
    monkeypatch.setitem(release, "hf_metadata", public)
    public_records = {name: {"sha256": digest} for name, digest in public.items()}

    assert checkpoint.identify(original, original_only=True) == MODEL_ID
    assert checkpoint.identify(public_records) == MODEL_ID
    with pytest.raises(ValueError, match="pinned checkpoint releases"):
        checkpoint.identify(public_records, original_only=True)
    with pytest.raises(ValueError, match="pinned checkpoint releases"):
        checkpoint.identify({**public_records, "norm_stats.json": original["norm_stats.json"]})


@pytest.mark.parametrize("target", ["nvidia/rtx4090", "nvidia/pro6000", "nvidia/h100"])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["cot", "nocot"])
def test_build_and_validate(tmp_path, inputs, runtime, library, target, tp, mode):
    out = tmp_path / "out"
    source = resolve_model(inputs)
    receipt = build_model(
        source,
        plan="dm1/w8a16_graph",
        target=target,
        dm1_runtime=runtime,
        dm1_library=library,
        dm1_tp=tp,
        dm1_mode=mode,
        out=out,
    )
    assert receipt.status == "candidate"
    assert receipt.pending == ["fixed_input_parity"]
    manifest = load_bundle(out, require_parity=False)
    assert manifest["schema_version"] == 2
    assert manifest["model_id"] == MODEL_ID
    assert manifest["plan"] == "dm1/w8a16_graph"
    assert manifest["runtime"] == {
        "executable": "runtime/bin/dexinf",
        "config": "runtime_config.json",
        "library": "runtime/lib/libdexinf_dm1.so",
    }
    assert set(manifest["files"]) == {
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
        *manifest["runtime"].values(),
    }
    assert {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()} == set(
        manifest["files"]
    ) | {"manifest.json"}
    assert manifest["files"]["runtime/lib/libdexinf_dm1.so"] == file_record(library)
    assert manifest["contract"]["enable_cot"] is (mode == "cot")
    cfg = read_json(out / "runtime_config.json")
    assert (
        manifest["runtime_config"]
        == cfg
        == {
            "checkpoint_dir": str(inputs),
            "config_sha256": checkpoint.CHECKPOINTS[MODEL_ID]["metadata"]["config.json"],
            "norm_stats_sha256": checkpoint.CHECKPOINTS[MODEL_ID]["metadata"]["norm_stats.json"],
            "model_safetensors_header_sha256": source.identity["external_weights"]["header_sha256"],
            "model_safetensors_size_bytes": source.identity["external_weights"]["size_bytes"],
            "model_safetensors_sha256": checkpoint.CHECKPOINTS[MODEL_ID]["weights_sha256"],
            "infer_preset": f"piperx_{mode}_tp{tp}",
            "tp_size": tp,
            "num_replicas": 1,
            "speculative_cot": mode == "cot",
            "speculative_cot_k": (
                0
                if mode == "nocot"
                else {
                    "nvidia/rtx4090": [8, 8, 8, 8],
                    "nvidia/pro6000": [8, 6, 8, 6],
                    "nvidia/h100": [4, 6, 8, 8],
                }[target][(1, 2, 4, 8).index(tp)]
            ),
        }
    )


def test_library_build_option_and_defaults(tmp_path, monkeypatch, inputs, library):
    args = [
        "build",
        "--model",
        MODEL_ID,
        "--plan",
        "dm1/w8a16_graph",
        "--out",
        str(tmp_path / "out"),
    ]
    assert parser().parse_args([*args, "--dm1-library", str(library)]).dm1_library == str(library)
    with pytest.raises(SystemExit):
        parser().parse_args([*args, "--dm1-engine-source", str(tmp_path)])

    source = resolve_model(inputs)
    monkeypatch.delenv("DEXINF_DM1_LIBRARY", raising=False)
    opts = {
        "plan": "dm1/w8a16_graph",
        "runtime_source": tmp_path,
        "out": tmp_path / "out",
        "dry_run": True,
    }
    receipt = build_model(source, **opts)
    assert receipt.status == "planned"
    assert receipt.provenance["runtime_library"] == str(tmp_path / "build/dm1/libdexinf_dm1.so")
    assert receipt.provenance["runtime_config"]["infer_preset"] == "piperx_cot_tp1"

    monkeypatch.setenv("DEXINF_DM1_LIBRARY", str(library))
    assert build_model(source, **opts).provenance["runtime_library"] == str(library)
    override = tmp_path / "override.so"
    assert build_model(source, dm1_library=override, **opts).provenance["runtime_library"] == str(
        override
    )
    assert not opts["out"].exists()


@pytest.mark.parametrize("content", [None, b"shared library", b"\x7fELF", "executable"])
def test_build_requires_elf_shared_object(tmp_path, inputs, runtime, content):
    out = tmp_path / "out"
    library = tmp_path / "libdexinf_dm1.so"
    if isinstance(content, bytes):
        library.write_bytes(content)
    elif content == "executable":
        library.symlink_to(runtime)
    with pytest.raises(ArtifactError, match="Missing DM1 native library|ELF shared object"):
        build_model(
            resolve_model(inputs),
            plan="dm1/w8a16_graph",
            dm1_runtime=runtime,
            dm1_library=library,
            out=out,
        )
    assert not out.exists()


@pytest.fixture
def native_bundle(tmp_path, inputs, runtime, library):
    out = tmp_path / "out"
    build_model(
        resolve_model(inputs),
        plan="dm1/w8a16_graph",
        dm1_runtime=runtime,
        dm1_library=library,
        dm1_tp=2,
        dm1_mode="cot",
        out=out,
    )
    return out


def test_rejects_legacy_worker_runtime(native_bundle):
    path = native_bundle / "manifest.json"
    manifest = read_json(path)
    manifest["runtime"]["worker"] = "worker_entry.py"
    del manifest["runtime"]["library"]
    write_json(path, manifest)
    with pytest.raises(ArtifactError, match="v2 runtime contract"):
        load_bundle(native_bundle, require_parity=False)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("python_executable", sys.executable),
        ("engine_source_root", "engine_source"),
    ],
)
def test_rejects_legacy_config_fields(native_bundle, key, value):
    path = native_bundle / "manifest.json"
    manifest = read_json(path)
    cfg_path = native_bundle / "runtime_config.json"
    manifest["runtime_config"][key] = value
    write_json(cfg_path, manifest["runtime_config"])
    manifest["files"]["runtime_config.json"] = file_record(cfg_path)
    write_json(path, manifest)
    with pytest.raises(ArtifactError, match="selected topology"):
        load_bundle(native_bundle, require_parity=False)


@pytest.mark.parametrize(
    "relative",
    [
        "worker_entry.py",
        "runtime/fallback.py",
        "engine_source/profile.json",
        "bin/dexinf",
        "chat_template.jinja",
        "runtime/lib/unused.so",
    ],
)
@pytest.mark.parametrize("inventoried", [False, True])
def test_rejects_legacy_files(native_bundle, relative, inventoried):
    path = native_bundle / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    if inventoried:
        manifest_path = native_bundle / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["files"][relative] = file_record(path)
        write_json(manifest_path, manifest)
    with pytest.raises(ArtifactError, match=f"Unsupported DM1 runtime artifact: {relative}"):
        load_bundle(native_bundle, require_parity=False)


def test_requires_inventoried_library(native_bundle):
    path = native_bundle / "manifest.json"
    manifest = read_json(path)
    del manifest["files"][manifest["runtime"]["library"]]
    write_json(path, manifest)
    with pytest.raises(ArtifactError, match="Missing inventoried DM1 runtime asset"):
        load_bundle(native_bundle, require_parity=False)


def test_rejects_reinventoried_fake_library(native_bundle):
    path = native_bundle / "manifest.json"
    manifest = read_json(path)
    relative = manifest["runtime"]["library"]
    library = native_bundle / relative
    library.write_bytes(b"\x7fELF")
    manifest["files"][relative] = file_record(library)
    write_json(path, manifest)
    with pytest.raises(ArtifactError, match="ELF shared object"):
        load_bundle(native_bundle, require_parity=False)


@pytest.fixture
def parity_bundle(native_bundle):
    out = native_bundle
    cameras = read_json(out / "manifest.json")["contract"]["cameras"]
    requests, noise = [], []
    for case in ["joint-slow", "eef-slow"]:
        for frame in range(80, 150, 5):
            requests.append(
                {
                    "case": case,
                    "frame": frame,
                    "control_step": frame * 6,
                    "history_frames": list(range(frame - 80, frame, 5)),
                    "video_sha": hashlib.sha256(case.encode()).hexdigest(),
                    "prompt_tokens": 2488,
                    "tokens": 2,
                    "token_sha256": "2" * 64,
                    "normalized_sha256": "3" * 64,
                    "actions_sha256": "4" * 64,
                }
            )
            noise.append(
                {
                    "case": case,
                    "frame": frame,
                    "seed": 42 + frame,
                    "sha256": hashlib.sha256(bytes([frame])).hexdigest(),
                }
            )
    write_json(
        out / "validation/requests.json",
        {
            "requests": requests,
            "cameras": cameras,
            "instruction": "pick up the blue block",
            "enable_cot": True,
            "state": [0.0] * 14,
        },
    )
    write_json(out / "validation/noise.json", {"noise": noise})
    return out


def attest(bundle, *, evidence_updates=None, **coverage_updates):
    manifest_path = bundle / "manifest.json"
    digest = hash_file(manifest_path)
    hardware = {
        "host_sha256": "1" * 64,
        "gpu_uuid_sha256": ["2" * 64, "3" * 64],
        "routing_sha256": "4" * 64,
    }
    manifest = read_json(manifest_path)
    target = manifest["target"]["name"]
    record = bundle / "validation/fixed-input.json"
    write_json(
        record,
        {
            "schema_version": 1,
            "kind": "fixed_input_parity",
            "status": "passed",
            "bundle_sha256": digest,
            "source": {"model_sha256": manifest["source"]["model_sha256"]},
            "quality_claim": False,
            "evidence": {
                "comparison": "native_vs_original_engine",
                "hardware": hardware,
                "direct_hardware": hardware,
                "backend": "native",
                "target": target,
                "engine_sha": manifest["files"][manifest["runtime"]["library"]]["sha256"],
                "engine_profile": {"mode": "cot", "tp": 2},
                "direct_engine_sha": parity.direct_engine(target, 2, "cot")["engine_sha"],
                "direct_profile": parity.direct_identity(target, 2, "cot"),
                "trial": 1,
                "http_sha256": "1" * 64,
                "direct_sha256": "2" * 64,
                **(evidence_updates or {}),
            },
            "coverage": {
                "cases": 28,
                "stages": ["normalized_actions", "cot_tokens", "actions"],
                "request_sha256": hash_file(bundle / "validation/requests.json"),
                "noise_sha256": hash_file(bundle / "validation/noise.json"),
                **coverage_updates,
            },
        },
    )
    write_json(
        bundle / "validation/status.json",
        {
            "bundle_sha256": digest,
            "fixed_input": {
                "status": "passed",
                "record": "validation/fixed-input.json",
                "record_sha256": hash_file(record),
            },
        },
    )


@pytest.mark.parametrize(
    ("coverage", "error"),
    [
        ({}, None),
        ({"cases": 27}, "exactly 28"),
        ({"stages": ["normalized_actions", "cot_tokens"]}, "actions"),
        ({"stages": ["normalized_actions"]}, "cot_tokens"),
        ({"stages": ["cot_tokens"]}, "normalized actions"),
    ],
)
def test_dm1_parity_coverage(parity_bundle, coverage, error):
    attest(parity_bundle, **coverage)
    if error is None:
        assert load_bundle(parity_bundle)["family"] == "dm1"
    else:
        with pytest.raises(ArtifactError, match=error):
            load_bundle(parity_bundle)
        assert load_bundle(parity_bundle, require_parity=False)["family"] == "dm1"


@pytest.mark.parametrize(
    "field",
    [
        "comparison",
        "backend",
        "target",
        "engine_sha",
        "engine_profile",
        "direct_engine_sha",
        "hardware",
        "direct_hardware",
        "direct_profile",
        "trial",
        "http_sha256",
        "direct_sha256",
    ],
)
def test_mismatched_dm1_evidence(parity_bundle, field):
    attest(parity_bundle, evidence_updates={field: "unrelated"})
    with pytest.raises(ArtifactError, match="evidence"):
        load_bundle(parity_bundle)
    load_bundle(parity_bundle, require_parity=False)


@pytest.mark.parametrize("name", ["requests", "noise"])
def test_rehashed_dm1_placeholders_rejected(parity_bundle, name):
    path = parity_bundle / "validation" / f"{name}.json"
    data = read_json(path)
    data[name] = list(range(28))
    write_json(path, data)
    attest(parity_bundle)
    with pytest.raises(ArtifactError, match="parity cases"):
        load_bundle(parity_bundle)


@pytest.mark.parametrize("file", ["requests.json", "noise.json"])
def test_dm1_parity_files(parity_bundle, file):
    attest(parity_bundle)
    path = parity_bundle / "validation" / file
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ArtifactError, match=f"SHA256 mismatch: validation/{file}"):
        load_bundle(parity_bundle)
    path.unlink()
    with pytest.raises(ArtifactError, match=f"Missing or escaping artifact: validation/{file}"):
        load_bundle(parity_bundle)
    outside = parity_bundle.parent / file
    outside.write_bytes(original)
    path.symlink_to(outside)
    with pytest.raises(ArtifactError, match=f"symlinks.*validation/{file}"):
        load_bundle(parity_bundle)
    assert load_bundle(parity_bundle, require_parity=False)["family"] == "dm1"


@pytest.mark.parametrize(
    "file",
    [
        "model.safetensors",
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
    ],
)
def test_checkpoint_substitution_fails_even_with_same_size(inputs, native_bundle, file):
    path = inputs / file
    # Alter a payload byte, leaving tensor metadata and length intact.
    data = path.read_bytes()
    path.write_bytes(data.replace(b"50", b"51") if file == "config.json" else data[:-1] + b"X")
    with pytest.raises(ArtifactError):
        resolve_model(inputs)
    with pytest.raises(ArtifactError):
        load_bundle(native_bundle, require_parity=False)


def test_rejects_unrelated_elf_and_undefined_exports(tmp_path):
    from dexinf.models.dm1.bundle import _native_binary, _native_library

    with pytest.raises(ArtifactError, match="dm1 Cargo feature"):
        _native_binary(shutil.which("true"))
    fake = tmp_path / "incomplete.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(fake)],
        input=b"unsigned dexinf_dm1_abi_version_v1(void) { return 1; }"
        b"extern void dexinf_dm1_infer_v1(void);"
        b"void dexinf_dm1_create_v1(void) { dexinf_dm1_infer_v1(); }"
        b"void dexinf_dm1_destroy_v1(void) {}",
        check=True,
    )
    with pytest.raises(ArtifactError, match="Missing DM1 ABI exports: dexinf_dm1_infer_v1"):
        _native_library(fake)


def test_rejects_mismatched_elf_architecture(tmp_path, runtime, library):
    from dexinf.models.dm1.bundle import _native_library

    data = bytearray(library.read_bytes())
    data[18:20] = (183 if data[18] == 62 else 62).to_bytes(2, "little")
    wrong = tmp_path / "wrong.so"
    wrong.write_bytes(data)
    with pytest.raises(ArtifactError, match="architectures differ"):
        _native_library(wrong, runtime)


def test_dm1_flash_public_model_type_and_digest_set(inputs, monkeypatch):
    release = checkpoint.CHECKPOINTS[MODEL_ID]
    for key in ("metadata", "hf_metadata", "dm1_flash_metadata"):
        records = {k: {"sha256": v} for k, v in release[key].items()}
        assert checkpoint.match_metadata(records) == (MODEL_ID, key)
    records["norm_stats.json"]["sha256"] = release["metadata"]["norm_stats.json"]
    with pytest.raises(ValueError, match="pinned checkpoint"):
        checkpoint.identify(records)

    config = inputs / "config.json"
    write_json(config, {"model_type": "dm1_flash", "architectures": ["DM1FlashForCausalLM"]})
    monkeypatch.setitem(
        release, "dm1_flash_metadata", {**release["metadata"], "config.json": hash_file(config)}
    )
    resolved = resolve_model(inputs)
    assert resolved.model_id == MODEL_ID
    assert (
        resolved.definition["model_type"] == resolved.effective_config["model_type"] == "dm1_flash"
    )
    write_json(config, {"model_type": "dm1_flash", "architectures": ["Other"]})
    with pytest.raises(ArtifactError, match="pinned checkpoint"):
        resolve_model(inputs)
