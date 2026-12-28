"""Import the pinned HF Pi05 LIBERO weights into the existing verified format.

The Hub's FP32 tensors round to exactly the audited OpenPI BF16 inference
weights. This importer checks both identities; it does not relax the existing
candidate verifier or inherit the Hub wrapper's 50-action configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

from dexinf.artifacts import ArtifactError, utc8_now
from dexinf.models import get_definition
from dexinf.models.pi05.building.effective_identity import UNUSED_EXPERT_HEAD
from dexinf.models.pi05.building.inference_weights import (
    CONTENTS,
    PALIGEMMA_EMBED,
    PALIGEMMA_HEAD,
    PINNED_SOURCE_SHA256,
    verify_candidate,
)
from dexinf.models.pi05.building.conversion import (
    PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256,
    file_record,
)

HF_REPO = "lerobot/pi05_libero_base"
HF_REVISION = "5fcf06fc42b6717e22ab885fd381a096574b12c7"
HF_WEIGHT_SHA256 = "21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4"
HF_WEIGHT_BYTES = 14467165872
INFERENCE_CONFIG = {
    "action_dim": 32,
    "action_horizon": 10,
    "paligemma_variant": "gemma_2b",
    "action_expert_variant": "gemma_300m",
    "precision": "bfloat16",
}


def convert_weights(source: Path, output: Path) -> dict:
    """Write tensors one at a time, bounding memory by the embedding tensor."""
    import torch
    from safetensors import safe_open

    with safe_open(source, framework="pt", device="cpu") as reader:
        metadata = {PALIGEMMA_EMBED: PALIGEMMA_HEAD}
        if reader.metadata() != metadata:
            raise ArtifactError("HF Pi05 tied-embedding metadata differs")
        keys = sorted(key for key in reader.keys() if key != UNUSED_EXPERT_HEAD)
        if len(keys) != 811 or PALIGEMMA_HEAD not in keys or PALIGEMMA_EMBED in keys:
            raise ArtifactError("HF Pi05 tensor inventory differs")
        header = {"__metadata__": metadata}
        offset = 0
        for key in keys:
            view = reader.get_slice(key)
            if view.get_dtype() != "F32":
                raise ArtifactError(f"HF Pi05 tensor is not FP32: {key}")
            shape = view.get_shape()
            size = 2
            for dim in shape:
                size *= dim
            header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with output.open("xb") as writer:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for key in keys:
                value = reader.get_tensor(key).to(torch.bfloat16).contiguous()
                writer.write(memoryview(value.view(torch.uint16).numpy()).cast("B"))
            writer.flush()
            os.fsync(writer.fileno())
    return metadata


def import_checkpoint(checkpoint: Path, norm_stats: Path, tokenizer: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    source = checkpoint / "model.safetensors"
    weight = file_record(source)
    if weight != {"sha256": HF_WEIGHT_SHA256, "size_bytes": HF_WEIGHT_BYTES}:
        raise ArtifactError("HF Pi05 checkpoint differs from the pinned Hub weights")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-hf-", dir=out.parent) as name:
        staging = Path(name)
        alias = convert_weights(source, staging / "weights.safetensors")
        (staging / "config.json").write_text(json.dumps(INFERENCE_CONFIG, indent=2) + "\n")
        shutil.copyfile(norm_stats, staging / "norm_stats.json")
        shutil.copyfile(tokenizer, staging / "paligemma_tokenizer.model")
        files = {name: file_record(staging / name) for name in CONTENTS}
        manifest = {
            "schema_version": 1,
            "format": "pi05-inference-weights-candidate",
            "runnable": False,
            "created_at_utc8": utc8_now(),
            "model_id": "pi05-libero",
            "source_model_sha256": PINNED_SOURCE_SHA256,
            "upstream_commit": get_definition("pi05-libero")["upstream_commit"],
            "effective_weight_sha256": PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256,
            "tensor_count": 811,
            "excluded_tensor": UNUSED_EXPERT_HEAD,
            "tied_embedding_alias": alias,
            "files": files,
            "hf_source": {"repo_id": HF_REPO, "revision": HF_REVISION, "weight": weight},
            "conversion": "FP32-to-BF16, round-to-nearest-even; exclude unused expert head",
            "runtime_config_source": "pinned OpenPI pi05_libero, action_horizon=10",
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # Recompute the effective tensor digest, tokenizer/norm hashes and full
        # contract before publishing. A different HF model cannot acquire the
        # audited OpenPI source identity by changing this manifest.
        verify_candidate(staging)
        os.rename(staging, out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "norm-stats", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = import_checkpoint(args.checkpoint, args.norm_stats, args.tokenizer, args.out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "effective_weight_sha256": result["effective_weight_sha256"],
                "hf_source": result["hf_source"],
            }
        )
    )
