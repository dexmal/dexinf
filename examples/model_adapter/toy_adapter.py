"""Small CPU-only family adapter used by the model-extension example.

This module is deliberately not in ``dexinf.models.registry.BUILTINS``.  The
example launcher registers ``ADAPTER`` for its own process before constructing
the public dexinf CLI parser.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from dexinf.artifacts import (
    ArtifactError,
    canonical_digest,
    file_record,
    validate_files,
    write_json,
)
from dexinf.build.contracts import BuildResult
from dexinf.models.registry import Capability, ModelAdapter, Recipe
from dexinf.models.types import ResolvedModel


DEFINITION = {
    "family": "toy-copy",
    "model_id": "toy-copy-v1",
    "variant": "base",
    "hf_repo": None,
    "revision": "local-content-addressed",
    "cameras": [],
    "state_dim": 1,
    "action_dim": 1,
    "chunk_size": 1,
}


def definitions() -> list[dict]:
    return [DEFINITION]


def resolve(path: Path, **kwargs) -> ResolvedModel:
    package = kwargs.get("package")
    if not isinstance(package, dict):
        raise ArtifactError("toy-copy accepts a model_package, not an unlabelled directory")
    if package.get("family") != "toy-copy" or package.get("model_id") != "toy-copy-v1":
        raise ArtifactError("toy-copy package identity is invalid")
    if package.get("definition") != DEFINITION:
        raise ArtifactError("toy-copy definition differs from the registered contract")
    files = package.get("files")
    validate_files(path, files)
    if set(files) != {"weights.txt"}:
        raise ArtifactError("toy-copy package must inventory exactly weights.txt")
    identity = {
        "files": files,
        "model_sha256": canonical_digest(files),
        "source_format": "model_package",
    }
    effective = package.get("effective_config")
    if not isinstance(effective, dict):
        raise ArtifactError("toy-copy effective_config must be an object")
    return ResolvedModel(path, DEFINITION, identity, effective)


def register_build_arguments(parser) -> None:
    parser.add_argument(
        "--toy-scale",
        type=int,
        default=None,
        help="Integer written beside the copied payload (toy-copy family only)",
    )


def build_selection(request) -> dict:
    return {
        "model_id": request.source.model_id,
        "variant": request.source.variant,
        "sampling_mode": "copy",
    }


def build(request, context) -> BuildResult:
    scale = request.options.get("toy_scale", 1)
    if scale <= 0:
        raise ValueError("--toy-scale must be positive")
    out = Path(request.out).expanduser().absolute()
    if context.dry_run:
        return BuildResult(
            "planned",
            str(out),
            "copy",
            request.target,
            request.source.identity,
            pending=["write toy component"],
        )
    if out.exists():
        raise ArtifactError(f"Refusing to overwrite toy component directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        source_bytes = (request.source.path / "weights.txt").read_bytes()
        payload = source_bytes + f"scale={scale}\n".encode()
        (stage / "toy-component.bin").write_bytes(payload)
        manifest = {
            "schema_version": 1,
            "kind": "toy_build_components",
            "family": "toy-copy",
            "model_id": request.source.model_id,
            "recipe": "toy-copy/copy",
            "target": request.target,
            "source": request.source.identity,
            "options": {"toy_scale": scale},
            "files": {"toy-component.bin": file_record(stage / "toy-component.bin")},
        }
        write_json(stage / "manifest.json", manifest)
        validate_files(stage, manifest["files"])
        os.replace(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return BuildResult(
        "built",
        str(out),
        "copy",
        request.target,
        request.source.identity,
        components={"component": manifest["files"]["toy-component.bin"]},
        provenance={"manifest": "manifest.json"},
    )


ADAPTER = ModelAdapter(
    family="toy-copy",
    handlers={
        "definitions": "examples.model_adapter.toy_adapter:definitions",
        "resolve": "examples.model_adapter.toy_adapter:resolve",
        "register_build_arguments": "examples.model_adapter.toy_adapter:register_build_arguments",
        "build_selection": "examples.model_adapter.toy_adapter:build_selection",
        "build": "examples.model_adapter.toy_adapter:build",
    },
    recipes=(Recipe("toy-copy/copy", "copy", "CPU copy-component example"),),
    capabilities=(
        Capability(
            "build",
            "toy-copy/copy",
            ("nvidia/rtx4090d",),
            ("toy-copy-v1",),
            variants=("base",),
            sampling_modes=("copy",),
            artifact_kind="toy_build_components",
            runtime_kind=None,
        ),
    ),
    build_options=("toy_scale",),
    source_formats=("model_package",),
)


def create_source(out: Path) -> Path:
    """Create the example's content-addressed input package."""
    out = out.expanduser().absolute()
    if out.exists():
        raise ArtifactError(f"Refusing to overwrite toy source: {out}")
    out.mkdir(parents=True)
    weights = out / "weights.txt"
    weights.write_text("toy-weights-v1\n")
    write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "family": "toy-copy",
            "model_id": "toy-copy-v1",
            "definition": DEFINITION,
            "effective_config": {"format": "text-demo-v1"},
            "files": {"weights.txt": file_record(weights)},
        },
    )
    return out
