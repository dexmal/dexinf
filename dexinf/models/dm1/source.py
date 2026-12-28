"""Identify external checkpoints by metadata and full weight digests."""

from __future__ import annotations

import os
from pathlib import Path

from dexinf.artifacts import (
    ArtifactError,
    canonical_digest,
    contained_file,
    file_record,
    hash_file,
    validate_files,
    write_json,
)
from dexinf.models.types import ResolvedModel

from . import CAMERA_ALIASES, checkpoint

FAMILY = "dm1"
MODEL_TYPE = "dexbotic_dm05_qwen35"
FLASH_MODEL_TYPE = "dm1_flash"
MODEL_ID = checkpoint.DEFAULT_MODEL_ID
VARIANT = "piperx_history16"


def contract(enable_cot):
    return {
        "cameras": ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"],
        "camera_aliases": dict(CAMERA_ALIASES),
        "image_resolution": [640, 480],
        "history_frames": 16,
        "history_hz": 1.0,
        "state_dim": 14,
        "uses_state": False,
        "chunk_size": 50,
        "action_dim": 64,
        "enable_cot": enable_cot,
    }


def _definition(model_id, directory):
    return {
        "schema_version": 1,
        "model_id": model_id,
        "family": FAMILY,
        "model_type": MODEL_TYPE,
        "variant": VARIANT,
        "hf_repo": None,
        "revision": None,
        "local_checkpoint": directory,
        "modes": ["cot", "nocot"],
        **contract(True),
    }


def definitions():
    return [
        _definition(
            model_id, os.environ.get("DEXINF_DM1_CHECKPOINT", f"models/dm1/{release['directory']}")
        )
        for model_id, release in checkpoint.CHECKPOINTS.items()
    ]


def _raw(path, source_uri):
    path = path.resolve(strict=True)
    records = {name: file_record(contained_file(path, name)) for name in checkpoint.METADATA_FILES}
    try:
        model_id, metadata_key = checkpoint.match_metadata(records)
        weight_path = contained_file(path, "model.safetensors")
        weights = checkpoint.weights_identity(weight_path)
        weights["sha256"] = hash_file(weight_path)
    except ValueError as error:
        raise ArtifactError(str(error)) from error
    release = checkpoint.CHECKPOINTS[model_id]
    if weights["sha256"] != release["weights_sha256"]:
        raise ArtifactError(f"Expected DM1 {release['directory']}: model.safetensors differs")
    model = _definition(model_id, str(path))
    if metadata_key == "dm1_flash_metadata":
        model["model_type"] = FLASH_MODEL_TYPE
    identity = {
        "source_uri": str(source_uri),
        "checkpoint_dir": str(path),
        "files": records,
        "external_weights": weights,
        "model_sha256": canonical_digest(
            {"model_id": model_id, "files": records, "weights": weights}
        ),
    }
    effective = {"model_type": model["model_type"], **contract(model["enable_cot"])}
    return ResolvedModel(path, model, identity, effective, model["variant"])


def resolve(path, *, source_uri, revision=None, selected=None, package=None):
    if package is None:
        actual = _raw(path, source_uri)
        if selected is not None and actual.model_id != selected["model_id"]:
            raise ArtifactError("Checkpoint metadata differs from the registered model ID")
        return actual
    # Model packages carry small, inventoried metadata and a bound external checkpoint.
    source = package.get("source")
    checkpoint = source.get("checkpoint_dir") if isinstance(source, dict) else None
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_absolute():
        raise ArtifactError("DM1 model package lacks an absolute external checkpoint_dir")
    validate_files(path, package["files"])
    actual = _raw(Path(checkpoint), source_uri)
    if (
        actual.identity["model_sha256"] != source.get("model_sha256")
        or actual.identity["external_weights"] != source.get("external_weights")
        or actual.identity["files"] != source.get("files")
        or actual.identity["files"] != package["files"]
        or actual.definition != package["definition"]
        or actual.variant != package.get("variant")
        or actual.effective_config != package["effective_config"]
    ):
        raise ArtifactError("Model package differs from its external checkpoint")
    return actual


def write_package(source, stage):
    write_json(
        stage / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "family": FAMILY,
            "model_id": source.model_id,
            "variant": source.variant,
            "definition": source.definition,
            "source": source.identity,
            "files": source.identity["files"],
            "effective_config": source.effective_config,
        },
    )
