"""Shared target-identity decisions exercised through actual Python bundle loading.

These CPU files test integrity and target validation, not native code execution.
Rust consumes the same case matrix at its target contract boundary.
"""

import json
from pathlib import Path

import pytest

from dexinf.artifacts import ArtifactError, load_bundle, read_json, write_json
from test_artifacts_models import add_pi05_build_receipts, make_bundle

_MATRIX = json.loads((Path(__file__).parent / "fixtures/target_identity_contract.json").read_text())
assert _MATRIX["schema_version"] == 1


def _bundle(root, family):
    make_bundle(root)
    manifest = read_json(root / "manifest.json")
    if family == "pi05":
        manifest.update(family="pi05", model_id="pi05-libero", plan="bf16_device_kv_full_graph")
        add_pi05_build_receipts(root, manifest)
        # The test's inventoried file is a CPU fixture, never a native library.
        manifest["runtime"]["pi05"] = {
            role: "runtime/dm05.toml"
            for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest")
        }
    return manifest


@pytest.mark.parametrize("case", _MATRIX["cases"], ids=lambda case: case["name"])
def test_shared_target_contract_through_load_bundle(case, tmp_path):
    root = tmp_path / "bundle"
    if case["family"] == "pi05" and case["target"]["name"] == "nvidia/thor":
        from test_pi05_thor_rust import thor_bundle

        manifest = thor_bundle(root, "bf16")
    else:
        manifest = _bundle(root, case["family"])
    manifest["target"] = case["target"]
    write_json(root / "manifest.json", manifest)
    if case["accepted"]:
        assert load_bundle(root, require_parity=False)["target"] == case["target"]
    else:
        with pytest.raises(ArtifactError):
            load_bundle(root, require_parity=False)
