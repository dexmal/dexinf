"""Verify PI0.5 TorchScript vision without importing OpenPI or Transformers."""

from __future__ import annotations

import argparse
from dexinf.artifacts import hash_file
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = torch.jit.load(str(args.artifact), map_location=args.device).eval()
    counts = []
    with np.load(args.fixture, allow_pickle=False) as archive, torch.inference_mode():
        indices = sorted(
            int(key.split("_", 1)[1])
            for key in archive.files
            if key.startswith("image_") and key.split("_", 1)[1].isdigit()
        )
        if not indices or indices != list(range(len(indices))):
            raise ValueError("PI0.5 vision fixture image indices differ")
        for index in indices:
            pixels = (
                torch.from_numpy(archive[f"image_{index}"].copy())
                .to(args.device)
                .contiguous(memory_format=torch.channels_last)
            )
            if pixels.stride() != (150528, 1, 672, 3):
                raise ValueError("PI0.5 vision image memory layout differs")
            actual = model(pixels)
            bits = actual.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
            expected = archive[f"output_{index}"]
            if bits.shape != expected.shape:
                raise ValueError("PI0.5 vision output shape differs")
            counts.append(int(np.count_nonzero(bits != expected)))
    digest = hash_file(args.artifact)
    fixture_digest = hash_file(args.fixture)
    script_hasher = hash_file(Path(__file__))
    report = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-openpi-free-torchscript-vision-fixed-input-diagnostic",
        "artifact_sha256": digest,
        "fixture_sha256": fixture_digest,
        "script_sha256": script_hasher,
        "bitwise_mismatches": counts,
        "input_stride": [150528, 1, 672, 3],
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(args.device),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "exact": not any(counts),
        "openpi_imported": "openpi" in __import__("sys").modules,
        "transformers_imported": "transformers" in __import__("sys").modules,
        "not_native_runtime": True,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if any(counts):
        raise ValueError(f"PI0.5 vision output bits differ: {counts}")


if __name__ == "__main__":
    main()
