"""A relocated student still loads target-time tensors via the real adapter."""

# ruff: noqa: E402
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("opendm")

from dexinf.distill.export import export_student
from dexinf.models import export_model, resolve_model
from dexinf.models.dm05.snapflow import DM05DistillationAdapter, TARGET_KEYS
from test_snapflow_dm05 import _adapter, _source


def test_reexported_student_remains_self_contained_and_loads_all_target_time_weights(tmp_path):
    adapter = _adapter()
    with torch.no_grad():
        adapter.model.model.target_time_mlp.out_proj.bias.fill_(0.125)
    original = export_student(
        adapter,
        tmp_path / "student",
        source=_source(adapter, tmp_path / "teacher"),
        step=1,
        data_digest="tiny-reexport-fixture",
    )
    source = resolve_model(original)
    relocated = export_model(source, tmp_path / "relocated")
    original_manifest = (original / "manifest.json").read_bytes()
    shutil.rmtree(original)
    shutil.rmtree(tmp_path / "teacher")
    loaded = DM05DistillationAdapter.load_student(relocated, device="cpu")
    assert (relocated / "manifest.json").read_bytes() == original_manifest
    assert resolve_model(relocated).identity["model_sha256"] == source.identity["model_sha256"]
    for name in TARGET_KEYS:
        torch.testing.assert_close(
            loaded.model.state_dict()[name], adapter.model.state_dict()[name], rtol=0, atol=0
        )
