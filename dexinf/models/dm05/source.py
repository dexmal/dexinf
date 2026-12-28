"""DM05 single-file source and package loader contract."""

from __future__ import annotations
import copy
import shutil
from pathlib import Path
from dexinf.artifacts import (
    ArtifactError,
    canonical_digest,
    file_record,
    read_json,
    validate_files,
    write_json,
)
from dexinf.models.types import ResolvedModel


def get_definition(model_id):
    from dexinf.models import get_definition as lookup

    return lookup(model_id)


def definitions():
    from dexinf.models import definitions as lookup

    return lookup()


def _effective(config: dict, definition: dict) -> dict:
    if config.get("model_type") != "dm05" or config.get("action_dim") != 32:
        raise ArtifactError("Only DM05 with an internal action dimension of 32 is supported")
    effective = copy.deepcopy(config)
    effective["chunk_size"] = definition["chunk_size"]
    effective["dexinfer"] = {
        key: copy.deepcopy(definition[key])
        for key in (
            "model_id",
            "family",
            "cameras",
            "image_prompts",
            "state_dim",
            "action_dim",
            "chunk_size",
            "add_state",
            "sampling",
        )
    }
    return effective


def _validate_definition(definition: dict, variant: str = "base") -> dict:
    if not isinstance(definition, dict):
        raise ArtifactError("Model definition must be an object")
    known = get_definition(definition.get("model_id", ""))
    for key in (
        "family",
        "cameras",
        "image_prompts",
        "state_dim",
        "action_dim",
        "chunk_size",
        "add_state",
    ):
        if definition.get(key) != known[key]:
            raise ArtifactError(f"Model definition changes registered {key}: {known['model_id']}")
    # Older packages inherit the registered model's prompt contract. Precision
    # recipes cannot change it, including the capitalization of the robot label.
    if (
        definition.get("robot_prompt_label", known["robot_prompt_label"])
        != known["robot_prompt_label"]
    ):
        raise ArtifactError(
            f"Model definition changes registered robot_prompt_label: {known['model_id']}"
        )
    expected_sampling = (
        {"method": "snapflow1", "steps": 1} if variant == "snapflow1" else known["sampling"]
    )
    if variant not in {"base", "snapflow1"} or definition.get("sampling") != expected_sampling:
        raise ArtifactError("Model variant and sampling contract disagree")
    return definition


def resolve(path, *, source_uri, revision=None, selected=None, package=None):
    if package is not None:
        if (
            type(package.get("schema_version")) is not int
            or package["schema_version"] != 1
            or package.get("kind") != "model_package"
        ):
            raise ArtifactError("Expected model_package schema version 1, not a deployment bundle")
        for key in ("definition", "files", "effective_config"):
            if key not in package:
                raise ArtifactError(f"Incomplete model package: missing {key}")
        definition = _validate_definition(package["definition"], package.get("variant", "base"))
        if package.get("model_id") != definition["model_id"] or package.get("family") != "dm05":
            raise ArtifactError("Package identity disagrees with its model definition")
        inventory = package["files"]
        validate_files(path, inventory)
        for name in (
            "config.json",
            "norm_stats.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
        ):
            if name not in inventory:
                raise ArtifactError(f"Missing required model asset: {name}")
        if "model.safetensors" not in inventory:
            raise ArtifactError("The loader's model.safetensors must be in the package inventory")
        # The first release supports the public single-file checkpoint layout.
        # Never hash an unrelated tensor file while the loader reads different bytes.
        for unsupported in (
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ):
            if (path / unsupported).exists():
                raise ArtifactError(f"Unsupported alternate weight layout: {unsupported}")
        for asset in path.rglob("*"):
            relative = asset.relative_to(path).as_posix()
            if relative == "manifest.json" or ".git" in asset.relative_to(path).parts:
                continue
            if asset.is_file() and asset.suffix in {
                ".json",
                ".jinja",
                ".model",
                ".txt",
                ".py",
                ".safetensors",
                ".bin",
            }:
                if relative not in inventory:
                    raise ArtifactError(
                        f"Loader-visible asset is not bound to the package: {relative}"
                    )
        effective = _effective(read_json(path / "config.json"), definition)
        if effective != package.get("effective_config"):
            raise ArtifactError("Effective model config differs from the imported contract")
        revision = package.get("source", {}).get("revision")
    else:
        # Size rejects unrelated checkpoints cheaply; actual identity always hashes bytes.
        weight = path / "model.safetensors"
        possible = [
            d
            for d in ([selected] if selected else definitions())
            if d["family"] == "dm05"
            if weight.is_file()
            and weight.stat().st_size == d["files"]["model.safetensors"]["size_bytes"]
        ]
        if not possible:
            raise ArtifactError(
                "Unregistered raw checkpoint; provide a model_package manifest with its model definition"
            )
        record = file_record(weight)
        definition = next((d for d in possible if d["files"]["model.safetensors"] == record), None)
        if definition is None:
            raise ArtifactError(
                "Raw weights do not match a registered model; a custom checkpoint requires a model manifest"
            )
        inventory = {"model.safetensors": record}
        for relative, expected in definition["files"].items():
            if relative == "model.safetensors":
                continue
            asset = path / relative
            if not asset.is_file():
                raise ArtifactError(f"Incomplete model: missing {relative}")
            actual = file_record(asset)
            if actual != expected:
                raise ArtifactError(f"Model asset differs from registered revision: {relative}")
            inventory[relative] = actual
        revision = definition["revision"]
        effective = _effective(read_json(path / "config.json"), definition)
    identity = {
        "source_uri": source_uri,
        "revision": revision,
        "files": inventory,
        "model_sha256": canonical_digest(
            {"files": inventory, "definition": definition, "effective_config": effective}
        ),
    }
    return ResolvedModel(
        path.resolve(),
        definition,
        identity,
        effective,
        variant=package.get("variant", "base") if package else "base",
    )


def write_package(source, stage):
    if (source.path / "manifest.json").is_file():
        shutil.copyfile(source.path / "manifest.json", stage / "manifest.json")
    else:
        validate_files(stage, source.identity["files"])
        variant = "snapflow1" if source.definition["sampling"]["method"] == "snapflow1" else "base"
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "kind": "model_package",
                "model_id": source.model_id,
                "family": source.definition["family"],
                "variant": variant,
                "definition": source.definition,
                "effective_config": source.effective_config,
                "source": source.identity,
                "files": source.identity["files"],
            },
        )
