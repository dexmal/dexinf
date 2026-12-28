"""Boundary hooks observe actual OpenDM execution without changing its outputs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from dexinf.artifacts import file_record, read_json, write_json
from tools.scripts.compare_snapflow_boundaries import run as compare_boundaries
from tools.scripts.snapflow_boundaries import (
    capture_layer_boundaries,
    export_boundaries,
)


def test_real_bf16_student_boundaries_are_observers_and_restore_methods(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from test_snapflow_dm05 import _adapter, _batch

    adapter = _adapter("dm05-robotwin2")
    adapter.recipe = replace(adapter.recipe, precision_policy="bf16_mixed")
    adapter.model.set_precision_policy("bf16_mixed")
    adapter.model.to(dtype=torch.bfloat16)
    adapter.eval()
    batch = _batch("dm05-robotwin2")
    mask = batch.pop("action_mask")
    batch.pop("action")
    batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
    noise = torch.randn((2, 50, 32), dtype=torch.bfloat16)
    expert = adapter.model.model.action_expert
    original = expert._compute_suffix_layer
    with torch.inference_mode():
        expected = adapter.inference_action(initial_noise=noise, action_mask=mask, **batch)
        with capture_layer_boundaries(adapter) as captured:
            actual = adapter.inference_action(initial_noise=noise, action_mask=mask, **batch)
    assert expert._compute_suffix_layer == original

    assert torch.equal(actual, expected)
    assert actual.dtype == torch.float32
    assert captured["prefix_layer_0_input"].dtype == torch.bfloat16
    assert captured["prefix_layer_0_input"].shape == (2, 14, 16)
    assert captured["prefix_layer_0_qkv"].shape == (2, 14, 32)
    assert captured["prefix_layer_0_query"].shape == (2, 2, 14, 8)
    assert torch.equal(captured["prefix_layer_0_key"], captured["prefix_key_0"])
    assert captured["suffix_layer_-1"].shape == (2, 50, 16)
    assert captured["suffix_final_hidden"].shape == (2, 50, 16)
    assert captured["suffix_layer_0_mlp_hidden"].shape == (2, 50, 32)
    out = tmp_path / "boundaries"
    record = export_boundaries(out, captured)
    assert record["sha256"] == file_record(out / "boundaries.json")["sha256"]
    manifest = read_json(out / "boundaries.json")
    tensor = manifest["tensors"]["prefix_layer_0_input"]
    assert tensor["dtype"] == "torch.bfloat16"
    assert tensor["size_bytes"] == 2 * 14 * 16 * 2
    with pytest.raises(RuntimeError, match="diagnostic interruption"):
        with capture_layer_boundaries(adapter):
            raise RuntimeError("diagnostic interruption")
    assert expert._compute_suffix_layer == original


def test_boundary_comparison_crops_bucket_rows_and_head_sequences(tmp_path):
    np = pytest.importorskip("numpy")
    reference = tmp_path / "reference"
    native = tmp_path / "native"
    reference.mkdir()
    native.mkdir()
    shapes = {
        "prefix_layer_0_input": ((1, 2, 2), (3, 2)),
        "prefix_key_0": ((1, 2, 2, 1), (2, 3, 1)),
    }
    records = {}
    for name, (reference_shape, native_shape) in shapes.items():
        values = np.arange(1, 5, dtype="<f4").reshape(reference_shape)
        bits = (values.view("<u4") >> 16).astype("<u2")
        bits.tofile(reference / (name + ".bf16"))
        padded = np.full(native_shape, 0x42C6, dtype="<u2")  # BF16 99 padding.
        if name == "prefix_key_0":
            padded[:, :2, :] = bits[0]
        else:
            padded[:2] = bits[0]
        padded.tofile(native / (name + ".bf16"))
        records[name] = {
            "file": name + ".bf16",
            "dtype": "torch.bfloat16",
            "shape": list(reference_shape),
            **file_record(reference / (name + ".bf16")),
        }
    write_json(
        reference / "boundaries.json",
        {
            "kind": "snapflow_observed_layer_boundaries",
            "tensors": records,
        },
    )
    result = compare_boundaries(
        SimpleNamespace(
            boundaries=reference,
            native_dump=native,
            prefix_length=2,
            bucket=3,
            out=tmp_path / "comparison.json",
        )
    )
    assert all(item["bf16_bit_mismatches"] == 0 for item in result["boundaries"].values())
    assert result["boundaries"]["prefix_key_0"]["cropped_prefix_axis"] == 1
