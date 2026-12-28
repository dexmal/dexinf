"""Shared artifact rules, including the actual model loader's file inventory."""

from pathlib import Path

from dexinf.artifacts import (
    canonical_digest as digest_json,
    contained_file,
    file_record as file_record,
    hash_file as hash_file,
    read_json as read_json,
    utc8_now as now,
    validate_files as verify_files,
    write_json as write_json,
)

__all__ = [
    "digest_json",
    "file_record",
    "hash_file",
    "read_json",
    "now",
    "verify_files",
    "write_json",
    "model_digest",
    "safe_file",
    "verify_package",
]


def model_digest(manifest):
    return digest_json({key: manifest[key] for key in ("files", "definition", "effective_config")})


def safe_file(root, relative):
    """Resolve an inventoried file, or a candidate directory with a manifest."""
    # The same normalized-path and symlink rules apply to both cases.
    if isinstance(relative, str) and (Path(root) / relative).is_dir():
        return contained_file(root, relative + "/manifest.json").parent
    return contained_file(root, relative)


def verify_package(path):
    from dexinf.models import resolve_model

    path = Path(path).resolve()
    manifest_path = contained_file(path, "manifest.json")
    # This checks required assets, alternate/unbound loader-visible files,
    # effective definitions and the complete content inventory before loading.
    resolve_model(path)
    return read_json(manifest_path)
