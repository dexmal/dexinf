"""PI0.5 build-input kit validation and Rust-only orchestration tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from dexinf.artifacts import ArtifactError, file_record, hash_file
from dexinf.models.pi05 import build_from_assets as assets


@pytest.fixture
def historical_abi_kit(tmp_path):
    # Fixed hashes from ea90417, which accepted the 20261024 SM89 kit.
    # Do not derive this receipt from the source under test.
    fixture = Path(__file__).parent / "fixtures/pi05_sm89_20261024_abi.json"
    proof = tmp_path / "kit/proof/historical-rust-build.json"
    proof.parent.mkdir(parents=True)
    shutil.copyfile(fixture, proof)
    return proof.parent.parent, {"files": {"proof/historical-rust-build.json": file_record(proof)}}


def test_current_source_accepts_historical_sm89_abi(historical_abi_kit):
    kit, manifest = historical_abi_kit
    assets._verify_abi(kit, Path(__file__).resolve().parents[1], manifest)


@pytest.mark.parametrize("name", assets.ABI_HEADERS)
def test_historical_sm89_abi_still_rejects_changed_bytes(tmp_path, historical_abi_kit, name):
    kit, manifest = historical_abi_kit
    source = Path(__file__).resolve().parents[1]
    runtime = tmp_path / "source"
    native = runtime / "runtime/native/pi05"
    native.mkdir(parents=True)
    for header in assets.ABI_HEADERS:
        shutil.copyfile(source / "runtime/native/pi05" / header, native / header)
    with (native / name).open("ab") as stream:
        stream.write(b"\n// byte drift must still be rejected\n")
    with pytest.raises(ArtifactError, match=f"ABI differ: {name}"):
        assets._verify_abi(kit, runtime, manifest)


def test_historical_sm89_abi_requires_proof(tmp_path):
    with pytest.raises(ArtifactError, match="lacks historical Rust ABI provenance"):
        assets._verify_abi(tmp_path, tmp_path, {"files": {}})


def test_plan_rebinding_rejects_escape_before_builder(tmp_path):
    root = tmp_path / "kit"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"bound asset")
    plan = root / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "assets": {"engine": {"path": "../escape.bin", **file_record(payload)}},
                "provenance": {"identity": "unchanged"},
            }
        )
    )
    manifest = {"files": {"payload.bin": file_record(payload), "plan.json": file_record(plan)}}
    with pytest.raises(ArtifactError, match="relative and normalized"):
        assets._materialize_plan(
            root, manifest, "plan.json", "vision", tmp_path / "materialized.json"
        )


def test_build_from_assets_only_builds_rust_then_uses_strict_assembler(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "assetkit.json").write_text("{}\n")
    runtime = tmp_path / "source"
    runtime.mkdir()
    provider = tmp_path / "providers"
    provider.mkdir()
    provider_licenses = tmp_path / "provider-licenses"
    provider_licenses.mkdir()
    (provider_licenses / "LICENSE").write_text("license")
    candidate = kit / "candidate"
    candidate.mkdir()
    (candidate / "native").mkdir()
    native = {}
    for role in ("model", "tokenizer", "jpeg"):
        native[role] = kit / role
        native[role].mkdir()
    plans = {}
    for backend in ("vision", "prefix"):
        plans[backend] = kit / f"{backend}.json"
        plans[backend].write_text("{}\n")
    seen = {}

    def validate(inputs, runtime_source, plan_out):
        seen["validated"] = (inputs, runtime_source, plan_out)
        return {"candidate": candidate, "native": native, "plans": plans}

    def snapshot(source, workspace):
        workspace.mkdir()
        seen["snapshot"] = (source, workspace)
        return {"Cargo.lock": "a" * 64}

    def rust(workspace, model, tokenizer, jpeg, **kwargs):
        binary = workspace / "target/release/dexinf"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"fresh rust binary")
        receipt = workspace / "rust-build.json"
        receipt.write_text("{}\n")
        seen["rust"] = (
            workspace,
            model,
            tokenizer,
            jpeg,
            kwargs,
            os.environ.get("LD_LIBRARY_PATH"),
        )
        return receipt

    def assemble(candidate_arg, model, tokenizer, jpeg, executable, out, **kwargs):
        seen["assemble"] = (
            candidate_arg,
            model,
            tokenizer,
            jpeg,
            executable,
            out,
            kwargs,
            os.environ.get("LD_LIBRARY_PATH"),
        )
        out.mkdir()
        return {"path": str(out), "candidate": True, "manifest_sha256": "b" * 64}

    monkeypatch.setattr(assets, "validate_assetkit", validate)
    monkeypatch.setattr(assets, "snapshot_workspace", snapshot)
    monkeypatch.setattr(assets, "build_rust", rust)
    monkeypatch.setattr(assets, "assemble", assemble)
    monkeypatch.setattr(
        assets,
        "_preflight_native_providers",
        lambda native, directories: seen.setdefault("preflight", (native, directories)),
    )
    out = tmp_path / "bundle"
    result = assets.build_from_assets(
        kit,
        runtime,
        out,
        cargo="pinned-cargo",
        offline=True,
        scratch_parent=tmp_path,
        provider_lib_dirs=[provider],
        bundle_providers=True,
        provider_license_dir=provider_licenses,
    )
    assert result["candidate"] is True
    assert result["compiled_scope"] == "rust-dexinf-only"
    assert result["input_assetkit_sha256"] == hash_file(kit / "assetkit.json")
    assert seen["rust"][-2]["cargo"] == "pinned-cargo"
    assert seen["rust"][-2]["offline"] is True
    rust_link_dirs = seen["rust"][-1].split(os.pathsep)
    assert str(candidate / "native") in rust_link_dirs
    assert str(provider) in rust_link_dirs
    assembled = seen["assemble"]
    assert assembled[0] == candidate
    assert assembled[4].name == "dexinf"
    assert assembled[-2]["rust_build_record"].name == "rust-build.json"
    assert assembled[-2]["sampling_mode"] == "raw_euler_n1"
    assert assembled[-2]["vision_trt_plan"] == plans["vision"]
    assert assembled[-2]["prefix_trt_plan"] == plans["prefix"]
    assert assembled[-2]["bundle_providers"] is True
    assert assembled[-2]["provider_source_dir"] == provider
    assert assembled[-2]["provider_license_dir"] == provider_licenses
    assert assembled[-1] == str(provider)


def test_checksum_index_is_canonical_and_does_not_self_reference(tmp_path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"payload")
    manifest = {"files": {"payload.bin": file_record(payload)}}
    assetkit = tmp_path / "assetkit.json"
    assetkit.write_text(json.dumps(manifest) + "\n")
    checksums = tmp_path / "SHA256SUMS"
    checksums.write_text(
        f"{hash_file(assetkit)}  assetkit.json\n{hash_file(payload)}  payload.bin\n"
    )
    assets._check_inventory(tmp_path, manifest)
    checksums.write_text(checksums.read_text().replace("payload.bin", "different.bin"))
    with pytest.raises(ArtifactError, match="SHA256SUMS differs"):
        assets._check_inventory(tmp_path, manifest)


@pytest.mark.parametrize("torch_metadata_version", ["2.7.1", "2.7.1+cu126"])
def test_discovers_pinned_wheel_provider_directories_without_imports(
    tmp_path, monkeypatch, torch_metadata_version
):
    site = tmp_path / "site-packages"
    expected = [
        site / "torch/lib",
        site / "nvidia/cudnn/lib",
        site / "nvidia/cuda_runtime/lib",
        site / "pillow.libs",
    ]
    for path in expected:
        path.mkdir(parents=True)
    (site / "torch/version.py").write_text("__version__ = '2.7.1+cu126'\ncuda = '12.6'\n")

    class Distribution:
        def __init__(self, version):
            self.version = version

        def locate_file(self, relative):
            assert relative == ""
            return site

    versions = {"torch": torch_metadata_version, "Pillow": "11.2.1"}
    monkeypatch.setattr(
        assets.metadata, "distribution", lambda package: Distribution(versions[package])
    )
    monkeypatch.setattr(assets.sysconfig, "get_paths", lambda: {"purelib": str(site)})
    assert assets._discover_python_provider_dirs() == [
        expected[0].resolve(),
        expected[2].resolve(),
        expected[1].resolve(),
        expected[3].resolve(),
    ]


def test_provider_discovery_rejects_cpu_torch_with_matching_base_version(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    (site / "torch").mkdir(parents=True)
    (site / "torch/version.py").write_text("__version__ = '2.7.1+cpu'\ncuda = None\n")

    class Distribution:
        def __init__(self, version):
            self.version = version

        def locate_file(self, relative):
            return site

    versions = {"torch": "2.7.1", "Pillow": "11.2.1"}
    monkeypatch.setattr(
        assets.metadata, "distribution", lambda package: Distribution(versions[package])
    )
    monkeypatch.setattr(assets.sysconfig, "get_paths", lambda: {"purelib": str(site)})
    with pytest.raises(ArtifactError, match="Torch 2.7.1\\+cu126 wheel"):
        assets._discover_python_provider_dirs()


def test_public_provider_library_path_uses_verified_discovery(monkeypatch, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr(assets, "_discover_python_provider_dirs", lambda: [first, second])
    assert assets.discover_provider_library_path() == os.pathsep.join((str(first), str(second)))


def test_native_provider_preflight_reports_missing_library_and_search_path(tmp_path, monkeypatch):
    native = {}
    for role, name in assets.NATIVE_LIBRARIES.items():
        native[role] = tmp_path / role
        native[role].mkdir()
        (native[role] / name).write_bytes(b"ELF fixture")
    provider = tmp_path / "provider"
    provider.mkdir()
    monkeypatch.setattr(
        assets.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="libtorch_cuda.so => not found\n", stderr=""
        ),
    )
    with pytest.raises(
        ArtifactError,
        match=(
            r"model provider preflight failed .*missing libtorch_cuda\.so.*"
            r"searched LD_LIBRARY_PATH=.*provider"
        ),
    ):
        assets._preflight_native_providers(native, [provider])


@pytest.mark.skipif(
    not os.environ.get("DEXINF_PI05_ASSETKIT"),
    reason="set DEXINF_PI05_ASSETKIT for the external real-asset CPU check",
)
def test_real_pi05_assetkit_passes_current_cpu_verifiers(tmp_path):
    source = Path(__file__).resolve().parents[1]
    result = assets.validate_assetkit(
        Path(os.environ["DEXINF_PI05_ASSETKIT"]), source, tmp_path / "plans"
    )
    assert (
        result["candidate_manifest"]["content_sha256"]
        == "5c4fce39cefb0a28ebdf62294d899bc7881bdbb1f17270509a7a2b8164682439"
    )
    assert set(result["native"]) == {"model", "tokenizer", "jpeg"}
    assert set(result["plans"]) == {"vision", "prefix"}
