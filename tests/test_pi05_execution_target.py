"""Inventoried CPU receipt tampering; these files never execute native code."""

import json
from pathlib import Path

import pytest

from dexinf.artifacts import ArtifactError, file_record, load_bundle, read_json, write_json
from test_artifacts_models import make_bundle

_MATRIX = json.loads(
    (Path(__file__).parent / "fixtures/pi05_build_target_contract.json").read_text()
)
assert _MATRIX["schema_version"] == 1


def _bundle(root, case):
    make_bundle(root)
    manifest = read_json(root / "manifest.json")
    manifest.update(
        family="pi05",
        model_id="pi05-libero",
        plan="bf16_device_kv_full_graph",
        target=_MATRIX["target"],
    )
    manifest["runtime"]["pi05"] = {
        role: "runtime/dm05.toml"
        for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest")
    }
    for role in ("stage", "model"):
        relative = f"provenance/{role}-build.json"
        write_json(root / relative, case[role])
        manifest["files"][relative] = file_record(root / relative)
    write_json(root / "manifest.json", manifest)
    return manifest


@pytest.mark.parametrize("case", _MATRIX["cases"], ids=lambda case: case["name"])
def test_shared_sm89_build_receipt_contract(case, tmp_path):
    root = tmp_path / "bundle"
    _bundle(root, case)
    if case["accepted"]:
        assert load_bundle(root, require_parity=False)["target"] == _MATRIX["target"]
    else:
        with pytest.raises(ArtifactError, match="PI0.5"):
            load_bundle(root, require_parity=False)


@pytest.mark.parametrize("role", ["stage", "model"])
def test_sm89_build_receipts_are_required_and_inventoried(tmp_path, role):
    root = tmp_path / "bundle"
    manifest = _bundle(root, _MATRIX["cases"][0])
    del manifest["files"][f"provenance/{role}-build.json"]
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="provenance must belong to bundle inventory"):
        load_bundle(root, require_parity=False)
