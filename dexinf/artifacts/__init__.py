"""Versioned artifact identity and file validation shared by offline tools."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path, PurePosixPath


class ArtifactError(ValueError):
    """An artifact is incomplete, incompatible, or no longer matches its identity."""


_LEGACY_RUNTIME_ENV = {
    "DEXINF_PI05_REQUEST_NOISE_SEED": "DEXINFER_PI05_REQUEST_NOISE_SEED",
    "DEXINF_PI05_TRACE": "DEXINFER_PI05_TRACE",
}


def runtime_environment_name(program: str | Path, current: str) -> str:
    """Return the environment spelling understood by a manifest-selected runtime."""
    if Path(program).name in {"dexinfer-server", "dexinfer-native"}:
        return _LEGACY_RUNTIME_ENV.get(current, current)
    return current


def runtime_environment(program: str | Path, environment: dict[str, str]) -> dict[str, str]:
    """Bridge new controls when a preserved bundle selects a pre-rename binary."""
    result = dict(environment)
    if Path(program).name not in {"dexinfer-server", "dexinfer-native"}:
        return result
    for current, legacy in _LEGACY_RUNTIME_ENV.items():
        current_value = result.get(current)
        legacy_value = result.get(legacy)
        if current_value is not None and legacy_value is not None and current_value != legacy_value:
            raise ArtifactError(f"Conflicting {current} and legacy {legacy} for an old runtime")
        if current_value is not None:
            result[legacy] = current_value
    return result


def runtime_executable(manifest: dict, role: str = "server") -> str:
    """Resolve a runtime identity, including archived version 1 records."""
    runtime = manifest.get("runtime", {})
    if manifest.get("schema_version") == 2:
        return runtime["executable"]
    return runtime[role]


def runtime_command(root: str | Path, manifest: dict, command: str) -> list[str]:
    """Build native argv for evaluation tools without a Python serving process."""
    if command not in {"serve", "infer"}:
        raise ValueError("Expected native serve or infer command")
    program = Path(root) / runtime_executable(manifest, "server" if command == "serve" else "infer")
    # Historical version 1 bundles remain usable by their archived evaluators.
    return [str(program)] + (
        [command] if manifest.get("schema_version") == 2 or command == "infer" else []
    )


def utc8_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: str | Path) -> dict:
    return parse_json(Path(path).read_text(), path)


def parse_json(text: str, path: str | Path) -> dict:
    value = json.loads(
        text,
        object_pairs_hook=_unique_keys,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ArtifactError(f"Non-finite JSON value: {value}")
        ),
    )
    if not isinstance(value, dict):
        raise ArtifactError(f"Expected a JSON object: {path}")
    return value


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: str | Path) -> dict:
    path = Path(path)
    before = path.stat()
    checksum = hash_file(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ArtifactError(f"File changed while hashing: {path}")
    return {"sha256": checksum, "size_bytes": after.st_size}


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive temporary file: concurrent writers must not share a temp path.
    import tempfile

    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def contained_file(root: str | Path, relative: str) -> Path:
    root = Path(root).resolve()
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ArtifactError(f"Invalid artifact path: {relative!r}")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(p in ("", ".", "..") for p in relative.split("/")):
        raise ArtifactError(f"Artifact path must be relative and normalized: {relative}")
    result = root.joinpath(*pure.parts)
    current = root
    for part in pure.parts:
        current /= part
        if current.is_symlink():
            raise ArtifactError(f"Artifact symlinks are not portable: {relative}")
    if not result.is_file() or not result.resolve().is_relative_to(root):
        raise ArtifactError(f"Missing or escaping artifact: {relative}")
    return result


def validate_files(root: str | Path, records: dict) -> None:
    if not isinstance(records, dict) or not records:
        raise ArtifactError("Artifact file inventory is empty")
    for relative, expected in records.items():
        path = contained_file(root, relative)
        if (
            not isinstance(expected, dict)
            or not re.fullmatch(r"[0-9a-f]{64}", str(expected.get("sha256", "")))
            or type(expected.get("size_bytes")) is not int
            or expected["size_bytes"] < 0
        ):
            raise ArtifactError(f"Invalid file identity: {relative}")
        if path.stat().st_size != expected["size_bytes"] or hash_file(path) != expected["sha256"]:
            raise ArtifactError(f"Artifact content mismatch: {relative}")


def verify_thor_quantized_weights(
    pack: str | Path,
    proof_path: str | Path,
    *,
    source_sha256: str,
    config_path: str | Path,
    suffix_length: int,
) -> dict:
    """Bind a Thor quantized pack to its source model, config and SM110 profile."""
    pack, proof_path = Path(pack), Path(proof_path)
    if any(p.is_symlink() or not p.is_file() for p in (pack, proof_path)):
        raise ArtifactError("Thor quantized pack and proof must be regular files")
    proof = read_json(proof_path)
    identity = file_record(pack)
    expected = {
        "format": "dm05_thor_fp8",
        "version": 1,
        "weight_profile_id": "dm05-thor-quantized-weights-v1",
        "suffix_length": suffix_length,
        "cuda_capability": [11, 0],
        "source_model_sha256": source_sha256,
        "source_config_sha256": hash_file(config_path),
        "pack_sha256": identity["sha256"],
        "pack_bytes": identity["size_bytes"],
    }
    if any(
        proof.get(key) != value or type(proof.get(key)) is not type(value)
        for key, value in expected.items()
    ):
        raise ArtifactError(
            "Thor quantized weight proof does not bind the source, config, profile and pack"
        )
    return proof


def load_bundle(path: str | Path, *, require_parity: bool = True) -> dict:
    path = Path(path).resolve()
    manifest_path = contained_file(path, "manifest.json")
    manifest = read_json(manifest_path)
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] not in (1, 2)
        or manifest.get("kind") != "execution_bundle"
    ):
        raise ArtifactError("Expected execution_bundle schema version 1 or 2")
    from dexinf.models.registry import get_adapter

    adapter = get_adapter(manifest.get("family"))
    if not isinstance(manifest.get("model_id"), str) or not manifest["model_id"]:
        raise ArtifactError("Missing or unsupported model identity")
    files = manifest.get("files")
    validate_files(path, files)
    runtime = manifest.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ArtifactError("Runtime must be an object")
    if manifest["schema_version"] == 2:
        if (
            "server" in runtime
            or "infer" in runtime
            or runtime.get("executable") != "runtime/bin/dexinf"
        ):
            raise ArtifactError("Version 2 requires one runtime executable: runtime/bin/dexinf")
        if {path for path in files if path.startswith("runtime/bin/")} != {"runtime/bin/dexinf"}:
            raise ArtifactError("Version 2 must contain only the dexinf binary")
    for role in ("executable",) if manifest["schema_version"] == 2 else ("server", "infer"):
        relative = runtime.get(role)
        if not isinstance(relative, str) or relative not in files:
            raise ArtifactError(f"Missing inventoried runtime executable: {role}")
        executable = contained_file(path, relative)
        if not os.access(executable, os.X_OK):
            raise ArtifactError(f"Runtime is not executable: {relative}")
    target = manifest.get("target", {})
    if (
        not isinstance(target, dict)
        or not isinstance(target.get("name"), str)
        or not target["name"]
    ):
        raise ArtifactError("Missing target compatibility contract")
    adapter.call("validate_bundle", path, manifest)
    if require_parity:
        status = read_json(contained_file(path, "validation/status.json"))
        digest = hash_file(manifest_path)
        if status.get("bundle_sha256") != digest:
            raise ArtifactError("Validation belongs to another bundle")
        parity = status.get("fixed_input", {})
        if not isinstance(parity, dict) or parity.get("status") != "passed":
            raise ArtifactError(
                "Fixed-input parity has not passed; use --candidate only for development"
            )
        record_path = contained_file(path, parity.get("record"))
        if hash_file(record_path) != parity.get("record_sha256"):
            raise ArtifactError("Parity record content mismatch")
        record = read_json(record_path)
        if record.get("bundle_sha256") != digest or record.get("status") != "passed":
            raise ArtifactError("Parity record is not a passing result for this bundle")
        if (
            type(record.get("schema_version")) is not int
            or record["schema_version"] != 1
            or record.get("kind") != "fixed_input_parity"
        ):
            raise ArtifactError("Expected fixed_input_parity schema version 1")
        source = record.get("source", {})
        expected_source = manifest.get("source", {}).get("model_sha256")
        if (
            not re.fullmatch(r"[0-9a-f]{64}", str(expected_source))
            or not isinstance(source, dict)
            or source.get("model_sha256") != expected_source
        ):
            raise ArtifactError("Parity source does not match the bundle model")
        coverage = record.get("coverage", {})
        if (
            not isinstance(coverage, dict)
            or type(coverage.get("cases")) is not int
            or coverage["cases"] < 1
            or not isinstance(coverage.get("stages"), list)
            or "normalized_actions" not in coverage["stages"]
        ):
            raise ArtifactError("Parity must cover real cases and full normalized actions")
        for key in ("request_sha256", "noise_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(coverage.get(key, ""))):
                raise ArtifactError(f"Parity coverage lacks {key}")
        if "validate_parity" in adapter.handlers:
            adapter.call("validate_parity", path, manifest, record)
    return manifest
