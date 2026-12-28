"""Resolve immutable model sources through explicit built-in family adapters."""

from __future__ import annotations
import json
import re
import shutil
import tempfile
from importlib.resources import files
from pathlib import Path
from dexinf.artifacts import ArtifactError, read_json
from .types import ResolvedModel
from .registry import adapters, get_adapter


def definitions() -> list[dict]:
    result = []
    for adapter in adapters():
        if adapter.definitions_package:
            root = files(adapter.definitions_package).joinpath("definitions")
            result.extend(
                json.loads(item.read_text())
                for item in sorted(root.iterdir(), key=lambda p: p.name)
                if item.name.endswith(".json")
            )
        elif "definitions" in adapter.handlers:
            result.extend(adapter.call("definitions"))
    ids = [definition["model_id"] for definition in result]
    if len(ids) != len(set(ids)):
        raise ArtifactError("Duplicate registered model definition")
    return result


def get_definition(model_id: str) -> dict:
    for definition in definitions():
        if definition["model_id"] == model_id:
            return definition
    raise ArtifactError(f"Unknown model definition: {model_id}")


def load_recipe(name: str) -> dict:
    path = Path(name)
    if path.is_file():
        return read_json(path)
    for adapter in adapters():
        if name in adapter.recipe_resources:
            package, resource = adapter.recipe_resources[name].split(":", 1)
            return json.loads(files(package).joinpath(resource).read_text())
    raise ArtifactError(f"Unknown recipe/protocol: {name}; supply a registered name or JSON file")


def _local_definition(source):
    # Existing directories take precedence over a registered local deployment ID.
    name = str(source)
    if "/" in name or Path(source).expanduser().exists():
        return None
    return next(
        (d for d in definitions() if d["model_id"] == name and d.get("local_checkpoint")), None
    )


def identify_adapter(source):
    """Inspect only source metadata/markers, before loading or hashing weights.

    None means the raw format is unrecognized; resolution will report that error.
    A declared package family always takes precedence and must agree with markers.
    """
    if str(source).startswith("hf://"):
        definition = next(
            (item for item in definitions() if item.get("hf_repo") == str(source)[5:]), None
        )
        return get_adapter(definition["family"]) if definition else None
    local = _local_definition(source)
    if local:
        return get_adapter(local["family"])
    root = Path(source).expanduser()
    manifest = root / "manifest.json"
    registered = adapters()
    config = root / "config.json"
    model_type = read_json(config).get("model_type") if config.is_file() else None
    typed = [item for item in registered if model_type in item.raw_model_types]
    matched = [
        adapter
        for adapter in registered
        if any((root / marker).is_file() for marker in adapter.raw_markers)
    ]
    if manifest.is_file():
        package = read_json(manifest)
        if (
            type(package.get("schema_version")) is not int
            or package["schema_version"] != 1
            or package.get("kind") != "model_package"
        ):
            raise ArtifactError("Expected model_package schema version 1, not a deployment bundle")
        definition = package.get("definition")
        if not isinstance(definition, dict):
            raise ArtifactError("Incomplete model package: missing definition")
        family = package.get("family")
        if definition.get("family") != family or package.get("model_id") != definition.get(
            "model_id"
        ):
            raise ArtifactError("Package identity disagrees with its model definition")
        adapter = get_adapter(family)
        if any(item.family != family for item in typed) or any(
            item.family != family
            and any((root / marker).is_file() for marker in item.exclusive_markers)
            for item in matched
        ):
            raise ArtifactError("Model package conflicts with another family's source marker")
        return adapter
    if typed:
        # A model_type identifies a specific safetensors family. Distinctive
        # markers of other formats (e.g. Orbax) still signal a conflict.
        matched = [
            item
            for item in matched
            if item not in typed and any((root / mark).is_file() for mark in item.exclusive_markers)
        ] + typed
    if len(matched) > 1:
        raise ArtifactError("Ambiguous model source: conflicting family source markers")
    return matched[0] if matched else None


def resolve_model(source: str | Path, revision: str | None = None) -> ResolvedModel:
    source_uri = str(source)
    selected = None
    adapter = identify_adapter(source)
    if source_uri.startswith("hf://"):
        repo = source_uri.removeprefix("hf://")
        selected = next((d for d in definitions() if d.get("hf_repo") == repo), None)
        if selected is None:
            raise ArtifactError(
                "Unregistered HF model; export a model package with its input/output definition"
            )
        revision = revision or selected["revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ArtifactError("HF revision must be an immutable 40-character commit SHA")
        if revision != selected["revision"]:
            raise ArtifactError(
                "This HF revision has no registered content contract; import an explicit model package"
            )
        try:
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise ArtifactError("HF download requires: pip install 'dexinf[hub]'") from error
        path = Path(
            snapshot_download(
                repo_id=repo, revision=revision, allow_patterns=list(selected["files"])
            )
        )
    else:
        selected = _local_definition(source)
        path = Path(selected["local_checkpoint"] if selected else source).expanduser().resolve()
        if revision is not None:
            raise ArtifactError(
                "--revision applies to HF sources; local models are identified by content"
            )
    if not path.is_dir():
        raise ArtifactError(f"Model directory does not exist: {path}")
    if adapter is None:
        raise ArtifactError(
            "Unregistered raw checkpoint; provide a model_package manifest with its model definition"
        )
    package = read_json(path / "manifest.json") if (path / "manifest.json").is_file() else None
    if package is not None:
        for key in ("definition", "files", "effective_config"):
            if key not in package:
                raise ArtifactError(f"Incomplete model package: missing {key}")
    resolved = adapter.call(
        "resolve",
        path,
        source_uri=source_uri,
        revision=revision,
        selected=selected,
        package=package,
    )
    if selected is not None and resolved.model_id != selected["model_id"]:
        raise ArtifactError("Resolved checkpoint disagrees with its registered model ID")
    return resolved


def export_model(source: ResolvedModel, out: str | Path) -> Path:
    out = Path(out).expanduser().absolute()
    if out.exists():
        raise ArtifactError(f"Refusing to overwrite model package: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for relative in source.identity["files"]:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.path / relative, target)
        get_adapter(source.definition["family"]).call("write_package", source, stage)
        copied = resolve_model(stage)
        if copied.identity["model_sha256"] != source.identity["model_sha256"]:
            raise ArtifactError("Model package changed after source resolution")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return out


def _effective(config, definition):
    """Compatibility helper; effective configuration remains family-owned."""
    return get_adapter(definition["family"]).call("effective", config, definition)


def _validate_definition(definition, variant="base"):
    if not isinstance(definition, dict):
        raise ArtifactError("Model definition must be an object")
    return get_adapter(definition.get("family")).call("validate_definition", definition, variant)
