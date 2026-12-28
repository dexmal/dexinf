#!/usr/bin/env python3
"""Compare observed BF16 boundaries, cropping native bucket padding explicitly."""

import argparse
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dexinf.artifacts import (  # noqa: E402
    contained_file,
    file_record,
    read_json,
    utc8_now,
    write_json,
)
from tools.scripts.compare_snapflow_reference import error_stats, read_bf16  # noqa: E402


def native_layout(name, shape, prefix_length, bucket):
    if not shape or shape[0] != 1:
        raise ValueError("Native boundary comparison requires batch size one")
    actual = list(shape[1:])
    axis = None
    if name.startswith("prefix_"):
        axis = 1 if len(actual) == 3 else 0
        if actual[axis] != prefix_length:
            raise ValueError("Prefix boundary shape disagrees with actual token length")
        actual[axis] = bucket
    return actual, axis


def run(args):
    import numpy as np

    if args.out.exists():
        raise ValueError("Refusing to overwrite a boundary comparison")
    if not 0 < args.prefix_length <= args.bucket:
        raise ValueError("Require 0 < prefix_length <= native bucket")
    directory = args.boundaries.resolve(strict=True)
    manifest = read_json(directory / "boundaries.json")
    if manifest.get("kind") != "snapflow_observed_layer_boundaries":
        raise ValueError("Expected an actual student boundary observation record")
    results = {}
    for name, record in manifest["tensors"].items():
        if record["dtype"] != "torch.bfloat16":
            raise ValueError("This comparator requires original BF16 boundaries")
        path = contained_file(directory, record["file"])
        if file_record(path) != {key: record[key] for key in ("sha256", "size_bytes")}:
            raise ValueError("Reference boundary content changed after observation")
        expected_bits, expected = read_bf16(path, record["shape"])
        native_path = contained_file(args.native_dump, name + ".bf16")
        shape, axis = native_layout(name, record["shape"], args.prefix_length, args.bucket)
        actual_bits, actual = read_bf16(native_path, shape)
        if axis is not None:
            selection = [slice(None)] * len(shape)
            selection[axis] = slice(0, args.prefix_length)
            actual_bits = actual_bits[tuple(selection)]
            actual = actual[tuple(selection)]
        expected, expected_bits = expected[0], expected_bits[0]
        results[name] = {
            **error_stats(actual, expected),
            "bf16_bit_mismatches": int(np.count_nonzero(actual_bits != expected_bits)),
            "elements": actual.size,
            "reference": file_record(path),
            "native": file_record(native_path),
            "native_shape_with_padding": shape,
            "cropped_prefix_axis": axis,
        }
    result = {
        "schema_version": 1,
        "kind": "student_observed_boundary_comparison",
        "created_at_utc8": utc8_now(),
        "reference_manifest": file_record(directory / "boundaries.json"),
        "script": file_record(Path(__file__)),
        "prefix_length": args.prefix_length,
        "native_bucket": args.bucket,
        "boundaries": results,
        "scope": "Actual executed boundary tensors; native padding cropped; not an operator injection or parity PASS",
        "acceptance": "not_assessed",
    }
    write_json(args.out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--native-dump", type=Path, required=True)
    parser.add_argument("--prefix-length", type=int, required=True)
    parser.add_argument("--bucket", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    result = run(parser.parse_args())
    for name, item in result["boundaries"].items():
        print(
            f"{name}: max={item['max_abs']:.9g} mean={item['mean_abs']:.9g} "
            f"bits={item['bf16_bit_mismatches']}/{item['elements']}"
        )
