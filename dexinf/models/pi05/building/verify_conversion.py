"""Read-only verifier for an official PI0.5 PyTorch reference conversion."""

from __future__ import annotations

import json
from pathlib import Path

from dexinf.artifacts import ArtifactError
from dexinf.models import get_definition, resolve_model
from dexinf.models.pi05.upstream import verify_upstream
from dexinf.models.pi05.building.effective_identity import effective_identity
from dexinf.models.pi05.building.conversion import (
    PATCH_FILES,
    PINNED_CONVERTER_SHA256,
    file_record,
    verify_effective_weight_identity,
)


def verify_conversion(raw: Path, converted: Path, openpi: Path) -> dict:
    """Require real current files, not merely self-consistent manifest claims."""
    import transformers

    source = resolve_model(raw)
    if source.model_id != "pi05-libero":
        raise ArtifactError("Expected the pinned pi05-libero raw checkpoint")
    upstream_sha = verify_upstream(openpi, get_definition("pi05-libero"))
    converter = file_record(openpi / "examples/convert_jax_model_to_pytorch.py")
    if converter["sha256"] != PINNED_CONVERTER_SHA256:
        raise ArtifactError("Openpi converter differs from the pinned reference")

    manifest = json.loads((converted / "dexinfer-pi05-conversion.json").read_text())
    weight = file_record(converted / "model.safetensors")
    identity = effective_identity(converted / "model.safetensors")
    verify_effective_weight_identity(identity)
    source_norm = file_record(raw / "assets/physical-intelligence/libero/norm_stats.json")
    target_norm = file_record(converted / "assets/physical-intelligence/libero/norm_stats.json")
    config = file_record(converted / "config.json")
    converted_config = json.loads((converted / "config.json").read_text())
    if (
        converted_config.get("action_dim") != 32
        or converted_config.get("action_horizon") != 10
        or converted_config.get("precision") != "bfloat16"
    ):
        raise ArtifactError("Converted PI0.5 config differs from pi05_libero")

    patch_root = openpi / "src/openpi/models_pytorch/transformers_replace"
    installed_root = Path(transformers.__file__).resolve().parent
    patches = {}
    for relative in PATCH_FILES:
        expected = file_record(patch_root / relative)
        observed = file_record(installed_root / relative)
        if observed != expected:
            raise ArtifactError(f"Installed Transformers patch differs from openpi: {relative}")
        patches[relative] = expected

    if (
        manifest.get("schema_version") != 1
        or manifest.get("model_id") != "pi05-libero"
        or manifest.get("format") != "openpi-pytorch-reference"
        or manifest.get("precision") != "bfloat16"
        or manifest.get("source_model_sha256") != source.identity["model_sha256"]
        or manifest.get("upstream_commit") != source.definition["upstream_commit"]
        or manifest.get("upstream_source_sha256") != upstream_sha
        or manifest.get("official_converter") != converter
        or manifest.get("transformers_patch_files") != patches
        or manifest.get("converted_weight") != weight
        or manifest.get("inference_weight_identity") != identity
        or manifest.get("converted_config") != config
        or manifest.get("norm_stats") != source_norm
        or target_norm != source_norm
    ):
        raise ArtifactError("Converted PI0.5 artifact is not bound to the pinned raw checkpoint")
    return manifest
