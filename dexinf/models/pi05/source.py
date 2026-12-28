"""Verify a staged openpi JAX/Orbax PI0.5 LIBERO checkpoint."""

from __future__ import annotations

import re
import hashlib
from importlib.resources import files
from pathlib import Path

from dexinf.artifacts import ArtifactError, canonical_digest, file_record, read_json, validate_files

SOURCE_BUCKET = "openpi-assets"
SOURCE_PREFIX = "checkpoints/pi05_libero/"
SOURCE_MANIFEST = "dexinfer-source-manifest.json"
REQUIRED = {
    "assets/physical-intelligence/libero/norm_stats.json",
    "params/_METADATA",
    "params/_sharding",
    "params/manifest.ocdbt",
    "params/ocdbt.process_0/manifest.ocdbt",
}


def _load_pinned(definition: dict) -> dict:
    resource = files("dexinf.models.pi05").joinpath("inventories", "pi05-libero.json")
    content = resource.read_bytes()
    if hashlib.sha256(content).hexdigest() != definition["source_inventory_sha256"]:
        raise ArtifactError("Registered PI0.5 source inventory has changed")
    return read_json(resource)


def load_pinned_inventory() -> dict:
    """Read the same content-pinned GCS inventory used by model resolution."""
    from dexinf.models import get_definition

    return _load_pinned(get_definition("pi05-libero"))


def resolve(path: Path, definition: dict) -> tuple[dict, dict]:
    """Return immutable identity and effective config after checking every loader file."""
    source_manifest = read_json(path / SOURCE_MANIFEST)
    if (
        source_manifest.get("source_bucket") != SOURCE_BUCKET
        or source_manifest.get("source_prefix") != SOURCE_PREFIX
    ):
        raise ArtifactError("PI0.5 source must be the pinned openpi pi05_libero checkpoint")
    objects = source_manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ArtifactError("PI0.5 source object inventory is empty")
    loader_files = {}
    generations = {}
    for item in objects:
        if not isinstance(item, dict):
            raise ArtifactError("PI0.5 source object record must be an object")
        relative = item.get("path")
        generation = item.get("generation")
        record = {"sha256": item.get("sha256"), "size_bytes": item.get("size_bytes")}
        if (
            not isinstance(relative, str)
            or relative in loader_files
            or not isinstance(generation, str)
            or not re.fullmatch(r"[0-9]+", generation)
        ):
            raise ArtifactError("Invalid or duplicate PI0.5 source object")
        loader_files[relative] = record
        generations[relative] = generation
    if not REQUIRED.issubset(loader_files) or not any(
        key.startswith("params/ocdbt.process_0/d/") for key in loader_files
    ):
        raise ArtifactError("PI0.5 checkpoint is missing parameter or normalization assets")
    pinned = _load_pinned(definition)
    pinned_objects = pinned.get("objects", [])
    pinned_files = {
        item["path"]: {"sha256": item["sha256"], "size_bytes": item["size_bytes"]}
        for item in pinned_objects
    }
    pinned_generations = {item["path"]: item["generation"] for item in pinned_objects}
    if (
        pinned.get("source_bucket") != SOURCE_BUCKET
        or pinned.get("source_prefix") != SOURCE_PREFIX
        or loader_files != pinned_files
        or generations != pinned_generations
    ):
        raise ArtifactError("PI0.5 checkpoint differs from the registered public GCS revision")
    inventory = {**loader_files, SOURCE_MANIFEST: file_record(path / SOURCE_MANIFEST)}
    validate_files(path, inventory)
    observed = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    extras = observed - set(inventory) - {"manifest.json"}
    if extras:
        raise ArtifactError(f"Uninventoried PI0.5 checkpoint files: {sorted(extras)}")
    effective = {
        "model_type": "pi05",
        "upstream_config": definition["upstream_config"],
        "upstream_commit": definition["upstream_commit"],
        "action_dim": definition["internal_action_dim"],
        "action_horizon": definition["chunk_size"],
        "discrete_state_input": definition["discrete_state_input"],
        "sampling": definition["sampling"],
    }
    if (path / "manifest.json").is_file():
        package = read_json(path / "manifest.json")
        if package.get("variant") != "base":
            raise ArtifactError("PI0.5 pinned Orbax model_package requires variant 'base'")
        if (
            package.get("kind") != "model_package"
            or package.get("schema_version") != 1
            or package.get("family") != "pi05"
            or package.get("model_id") != definition["model_id"]
            or package.get("definition") != definition
            or package.get("effective_config") != effective
            or package.get("files") != inventory
        ):
            raise ArtifactError("PI0.5 package contract differs from checkpoint")
    identity = {
        "source_uri": definition["source"],
        "revision": canonical_digest(generations),
        "generations": generations,
        "files": inventory,
        "model_sha256": canonical_digest(
            {"files": loader_files, "definition": definition, "effective_config": effective}
        ),
    }
    return identity, effective


def resolve_source(path, *, source_uri, revision=None, selected=None, package=None):
    from dexinf.models import get_definition
    from dexinf.models.types import ResolvedModel

    if not (path / SOURCE_MANIFEST).is_file():
        raise ArtifactError(
            "PI0.5 pinned Orbax source requires dexinfer-source-manifest.json; unsupported source format"
        )
    definition = get_definition("pi05-libero")
    identity, effective = resolve(path, definition)
    return ResolvedModel(path.resolve(), definition, identity, effective)


def write_package(source, stage):
    from dexinf.artifacts import write_json

    write_json(
        stage / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "model_id": source.model_id,
            "family": "pi05",
            "variant": "base",
            "definition": source.definition,
            "effective_config": source.effective_config,
            "source": source.identity,
            "files": source.identity["files"],
        },
    )
