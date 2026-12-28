"""Bind the openpi reference behavior to its exact inference source bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dexinf.artifacts import ArtifactError

SOURCE_TREES = ("src/openpi", "packages/openpi-client/src/openpi_client")
SOURCE_FILES = ("scripts/serve_policy.py", "examples/libero/main.py")
REFERENCE_SOURCE_TREE_SHA256 = "9db04dc36816a56768c93fa16b064c6bb7a49dfded8d8d359831e2b8c4007be9"
LIBERO_TREE_SHA256 = "20062bc12dc6a01ce5817ebfbf98f6c20190c93a838b3f81b33bc89135ea65d3"
LEROBOT_PYTHON_TREE_SHA256 = "6f982bbb9fb5e5766c6ad0b7dc7301c26a7a5b7c3adb0529aaa9cbd51e66270d"
PALIGEMMA_TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def python_tree_fingerprint(root: Path) -> str:
    paths = []
    for relative in SOURCE_TREES:
        base = root / relative
        if not base.is_dir():
            raise ArtifactError(f"Missing openpi source tree: {relative}")
        paths.extend(base.rglob("*.py"))
    paths.extend(root / relative for relative in SOURCE_FILES)
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ArtifactError("Openpi reference source is incomplete or contains symlinks")
    records = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    return hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify_upstream(root: Path, definition: dict) -> str:
    observed = python_tree_fingerprint(root)
    if (
        definition.get("upstream_commit") != "650c5b0283a49c42784fb5055a0507da2c6d347d"
        or observed != REFERENCE_SOURCE_TREE_SHA256
    ):
        raise ArtifactError(
            "openpi inference source differs from the pinned PI0.5 reference commit"
        )
    return observed


def verify_libero(root: Path) -> str:
    if not (root / "libero/libero/benchmark").is_dir():
        raise ArtifactError("Missing official LIBERO submodule")
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and ".git" not in path.relative_to(root).parts
        and "__pycache__" not in path.relative_to(root).parts
    )
    if any(path.is_symlink() for path in paths):
        raise ArtifactError("LIBERO evaluator source contains symlinks")
    records = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    observed = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if observed != LIBERO_TREE_SHA256:
        raise ArtifactError("LIBERO evaluator source differs from the pinned openpi submodule")
    return observed


def verify_lerobot(root: Path) -> str:
    base = root / "lerobot"
    if not base.is_dir():
        raise ArtifactError("Missing pinned LeRobot source")
    paths = sorted(base.rglob("*.py"))
    if any(path.is_symlink() for path in paths):
        raise ArtifactError("LeRobot source contains symlinks")
    records = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    observed = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if observed != LEROBOT_PYTHON_TREE_SHA256:
        raise ArtifactError("LeRobot Python source differs from the pinned openpi dependency")
    return observed


def verify_tokenizer() -> str:
    # PI0.5 loads this outside the Orbax checkpoint through openpi.shared.download.
    from openpi.shared import download

    path = download.maybe_download(
        "gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}
    )
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != PALIGEMMA_TOKENIZER_SHA256:
        raise ArtifactError("PaliGemma tokenizer bytes differ from the pinned PI0.5 reference")
    return observed
