"""Fused attention omission must not skip a declared observed boundary."""

from types import SimpleNamespace

import pytest

from dexinf.artifacts import file_record, write_json
from tools.scripts.compare_snapflow_boundaries import run


@pytest.mark.parametrize("name", ["suffix_layer_0_attention", "suffix_layer_0_probabilities"])
def test_missing_declared_boundary_is_an_error_despite_omission_metadata(tmp_path, name):
    reference, native = tmp_path / "reference", tmp_path / "native"
    reference.mkdir()
    native.mkdir()
    value = reference / (name + ".bf16")
    value.write_bytes(b"\x80\x3f")
    write_json(
        reference / "boundaries.json",
        {
            "kind": "snapflow_observed_layer_boundaries",
            "tensors": {
                name: {
                    "file": value.name,
                    "dtype": "torch.bfloat16",
                    "shape": [1, 1],
                    **file_record(value),
                }
            },
        },
    )
    write_json(
        native / "attention_output.json",
        {
            "omitted": [value.name],
            "omission_reason": "not_materialized_by_fused_attention",
        },
    )
    out = tmp_path / "comparison.json"
    with pytest.raises((ValueError, FileNotFoundError)):
        run(
            SimpleNamespace(
                boundaries=reference,
                native_dump=native,
                prefix_length=1,
                bucket=576,
                out=out,
            )
        )
    assert not out.exists()
