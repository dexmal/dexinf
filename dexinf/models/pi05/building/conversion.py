"""Bind an official openpi PyTorch conversion to its PI0.5 source checkpoint."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dexinf.artifacts import ArtifactError, hash_file
from dexinf.models import get_definition, resolve_model
from dexinf.models.pi05.upstream import verify_upstream
from dexinf.models.pi05.building.effective_identity import effective_identity

PATCH_FILES = (
    "models/paligemma/modeling_paligemma.py",
    "models/siglip/check.py",
    "models/siglip/modeling_siglip.py",
    "models/gemma/modeling_gemma.py",
    "models/gemma/configuration_gemma.py",
)
PINNED_CONVERTER_SHA256 = "62980fda1a1b1a09167d413232a2a9295db8370e52b58a70cfba52ef5d88c440"
PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256 = (
    "0b82fd6244e6c8ec0ce55fb9e8d5d0e0842d4f634b3c124e22347015f1960e6f"
)


def verify_effective_weight_identity(identity: dict) -> None:
    """Prevent a modified used tensor from acquiring the pinned source label."""
    if (
        identity.get("inference_tensor_count") != 811
        or identity.get("effective_weight_sha256") != PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256
    ):
        raise ArtifactError(
            "Converted PI0.5 inference weights differ from the audited source conversion"
        )


def file_record(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ArtifactError(f"Missing regular conversion file: {path}")
    return {"size_bytes": path.stat().st_size, "sha256": hash_file(path)}


def finalize(raw: Path, converted: Path, openpi: Path) -> dict:
    import safetensors
    import torch
    import transformers

    source = resolve_model(raw)
    if source.model_id != "pi05-libero":
        raise ArtifactError("Expected the pinned pi05-libero source checkpoint")
    upstream_sha = verify_upstream(openpi, get_definition("pi05-libero"))
    converter = file_record(openpi / "examples/convert_jax_model_to_pytorch.py")
    if converter["sha256"] != PINNED_CONVERTER_SHA256:
        raise ArtifactError("Openpi converter differs from the pinned reference commit")
    patch_root = openpi / "src/openpi/models_pytorch/transformers_replace"
    installed_root = Path(transformers.__file__).resolve().parent
    patches = {}
    for relative in PATCH_FILES:
        expected = file_record(patch_root / relative)
        observed = file_record(installed_root / relative)
        if observed != expected:
            raise ArtifactError(f"Isolated Transformers patch differs from openpi: {relative}")
        patches[relative] = expected

    config_path = converted / "config.json"
    config = json.loads(config_path.read_text())
    if (
        config.get("action_dim") != 32
        or config.get("action_horizon") != 10
        or config.get("precision") != "bfloat16"
    ):
        raise ArtifactError("Converted model config differs from pi05_libero")
    weight_path = converted / "model.safetensors"
    weight = file_record(weight_path)
    if weight["size_bytes"] < 1_000_000_000:
        raise ArtifactError("Converted PI0.5 weight file is unexpectedly small")
    with safetensors.safe_open(weight_path, framework="pt", device="cpu") as reader:
        tensor_count = len(reader.keys())
    if tensor_count != 812:
        raise ArtifactError("Converted PI0.5 tensor inventory differs from the pinned converter")
    inference_weight_identity = effective_identity(weight_path)
    verify_effective_weight_identity(inference_weight_identity)

    source_assets = raw / "assets"
    target_assets = converted / "assets"
    if not target_assets.exists():
        # The upstream converter looks for checkpoint_dir.parent/assets. The
        # published PI0.5 checkpoint instead stores assets inside checkpoint_dir.
        shutil.copytree(source_assets, target_assets)
    source_norm = file_record(source_assets / "physical-intelligence/libero/norm_stats.json")
    target_norm = file_record(target_assets / "physical-intelligence/libero/norm_stats.json")
    if target_norm != source_norm:
        raise ArtifactError("Converted PI0.5 norm assets differ from source")

    return {
        "schema_version": 1,
        "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "model_id": "pi05-libero",
        "format": "openpi-pytorch-reference",
        "precision": "bfloat16",
        "source_model_sha256": source.identity["model_sha256"],
        "upstream_commit": source.definition["upstream_commit"],
        "upstream_source_sha256": upstream_sha,
        "official_converter": converter,
        "transformers_patch_files": patches,
        "converted_weight": weight,
        "tensor_count": tensor_count,
        "inference_weight_identity": inference_weight_identity,
        "converted_config": file_record(config_path),
        "norm_stats": target_norm,
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "safetensors")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, required=True)
    args = parser.parse_args()
    manifest = finalize(args.raw, args.converted, args.openpi)
    destination = args.converted / "dexinfer-pi05-conversion.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(destination)
