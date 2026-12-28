"""Compare two saved PI0.5 stage traces without assuming an error tolerance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import ml_dtypes  # noqa: F401 - registers the bfloat16 dtype stored by JAX.
except ImportError:
    pass


def compare(left: Path, right: Path) -> dict:
    def numeric(value: np.ndarray) -> np.ndarray:
        # np.savez stores JAX ml_dtypes.bfloat16 as raw 2-byte void elements.
        # Reinterpret those bits rather than treating their byte strings as numbers.
        if value.dtype.kind == "V" and value.dtype.itemsize == 2:
            bits = value.view(np.uint16).astype(np.uint32) << 16
            return bits.view(np.float32).astype(np.float64)
        return value.astype(np.float64)

    def stats(x: np.ndarray, y: np.ndarray) -> dict:
        xv, yv = numeric(x), numeric(y)
        delta = np.abs(xv - yv)
        return {
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "p99_abs": float(np.percentile(delta, 99)),
            "exact": bool(np.array_equal(xv, yv)),
        }

    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        keys_a, keys_b = set(a.files), set(b.files)
        result = {
            "left": str(left),
            "right": str(right),
            "left_only": sorted(keys_a - keys_b),
            "right_only": sorted(keys_b - keys_a),
            "stages": {},
        }
        for key in sorted(keys_a & keys_b):
            x, y = a[key], b[key]
            item = {
                "left_shape": list(x.shape),
                "right_shape": list(y.shape),
                "left_dtype": str(x.dtype),
                "right_dtype": str(y.dtype),
            }
            if (
                key.startswith(("input_image/", "processed_image/"))
                and x.ndim == y.ndim == 4
                and x.shape[-1] == 3
                and y.shape[1] == 3
                and x.shape == y.transpose(0, 2, 3, 1).shape
            ):
                y = y.transpose(0, 2, 3, 1)
                item["layout_alignment"] = "right_nchw_to_nhwc"
            if x.shape == y.shape:
                item.update(stats(x, y))
                if key == "prefix_embeddings" and x.shape[1] == 968:
                    spans = (
                        ("base_image", 0, 256),
                        ("wrist_image", 256, 512),
                        ("masked_image", 512, 768),
                        ("language", 768, 968),
                    )
                    item["segments"] = {
                        name: stats(x[:, start:end], y[:, start:end]) for name, start, end in spans
                    }
            result["stages"][key] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["stages"], indent=2))
