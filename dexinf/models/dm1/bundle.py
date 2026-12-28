"""Publish small v2 execution bundles referring to the external DM1 checkpoint."""

from __future__ import annotations

import mmap
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from struct import Struct

from dexinf.artifacts import (
    ArtifactError,
    canonical_digest,
    contained_file,
    file_record,
    load_bundle,
    read_json,
    write_json,
)
from dexinf.build.contracts import BuildResult
from dexinf.targets import target_identity, validate_artifact_target

from .adapter import ADAPTER, TARGETS, topology
from .checkpoint import METADATA_FILES
from .source import FAMILY, contract, resolve

_RUNTIME = {
    "executable": "runtime/bin/dexinf",
    "config": "runtime_config.json",
    "library": "runtime/lib/libdexinf_dm1.so",
}


def _binding(source):
    records, weights = source.identity["files"], source.identity["external_weights"]
    return {
        "checkpoint_dir": str(source.path),
        "config_sha256": records["config.json"]["sha256"],
        "norm_stats_sha256": records["norm_stats.json"]["sha256"],
        "model_safetensors_header_sha256": weights["header_sha256"],
        "model_safetensors_size_bytes": weights["size_bytes"],
        "model_safetensors_sha256": weights["sha256"],
    }


def _runtime_checkout(options):
    source = options.get("runtime_source") or os.environ.get("DEXINF_RUNTIME_SOURCE")
    return Path(source).expanduser().resolve() if source else Path(__file__).resolve().parents[3]


def _runtime_path(options):
    override = options.get("dm1_runtime") or os.environ.get("DEXINF_DM1_RUNTIME")
    if override:
        return Path(override)
    return _runtime_checkout(options) / "target/release/dexinf"


_DM1_SYMBOLS = {f"dexinf_dm1_{name}_v1" for name in ("abi_version", "create", "infer", "destroy")}


def _native_binary(value):
    binary = Path(value).expanduser().resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ArtifactError(
            f"Missing DM1 runtime executable: {binary}. Build target/release/dexinf with "
            "the dm1 Cargo feature or pass --dm1-runtime."
        )
    with binary.open("rb") as stream:
        header = stream.read(64)
        if (
            len(header) < 64
            or not header.startswith(b"\x7fELF\x02\x01\x01")
            or int.from_bytes(header[16:18], "little") not in (2, 3)
            or not int.from_bytes(header[24:32], "little")
        ):
            raise ArtifactError(f"Expected a native dexinf ELF executable: {binary}")
        # The dm1 feature references each versioned symbol via dlsym. Never
        # execute a target binary on the packaging host to probe its features.
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image:
            if any(image.find(name.encode() + b"\0") < 0 for name in _DM1_SYMBOLS):
                raise ArtifactError("Expected dexinf built with the dm1 Cargo feature")
    return binary


def _library_path(options):
    override = options.get("dm1_library") or os.environ.get("DEXINF_DM1_LIBRARY")
    if override:
        return Path(override)
    return _runtime_checkout(options) / "build/dm1/libdexinf_dm1.so"


def _check_exports(library):
    """Check defined dynamic exports without running constructors from the bundle."""
    try:
        result = subprocess.run(
            ["readelf", "-W", "--dyn-syms", str(library)],
            env={**os.environ, "LC_ALL": "C"},
            capture_output=True,
            check=True,
            text=True,
            errors="replace",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ArtifactError("Cannot inspect DM1 ELF exports with readelf (binutils)") from exc
    exports = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        if (
            len(fields) >= 8
            and fields[3:6] == ["FUNC", "GLOBAL", "DEFAULT"]
            and fields[6].isdigit()
        ):
            exports.add(fields[7].split("@@", 1)[0])
    missing = _DM1_SYMBOLS - exports
    if missing:
        raise ArtifactError(f"Missing DM1 ABI exports: {', '.join(sorted(missing))}")


def _is_elf_shared_object(stream):
    """Distinguish shared libraries from PIE binaries without loading target code."""
    ident = stream.read(16)
    if (
        len(ident) != 16
        or ident[:4] != b"\x7fELF"
        or ident[4] not in (1, 2)
        or ident[5] not in (1, 2)
        or ident[6] != 1
    ):
        return False
    endian = "<" if ident[5] == 1 else ">"
    if ident[4] == 2:
        header = Struct(endian + "HHIQQQIHHH")
        program = Struct(endian + "IIQQQQQQ")
        dynamic = Struct(endian + "qQ")
        offset_index, length_index = 2, 5
        header_size = 64
    else:
        header = Struct(endian + "HHIIIIIHHH")
        program = Struct(endian + "IIIIIIII")
        dynamic = Struct(endian + "iI")
        offset_index, length_index = 1, 4
        header_size = 52
    fields = stream.read(header.size)
    if len(fields) != header.size:
        return False
    kind, _, version, _, table, _, _, size, entry_size, count = header.unpack(fields)
    file_size = os.fstat(stream.fileno()).st_size
    if (
        (kind, version, size, entry_size) != (3, 1, header_size, program.size)  # ET_DYN
        or table < header_size
        or count == 0
        or table + count * program.size > file_size
    ):
        return False
    stream.seek(table)
    programs = stream.read(count * program.size)
    if len(programs) != count * program.size:
        return False
    dynamic_segment = None
    has_load = False
    for segment in program.iter_unpack(programs):
        kind = segment[0]
        if kind == 3:  # PT_INTERP indicates an executable.
            return False
        if kind in (1, 2):  # PT_LOAD and PT_DYNAMIC
            offset, length = segment[offset_index], segment[length_index]
            if offset + length > file_size:
                return False
            if kind == 1:
                has_load = has_load or length > 0
            else:
                dynamic_segment = offset, length
    if not has_load or dynamic_segment is None:
        return False
    offset, length = dynamic_segment
    stream.seek(offset)
    for _ in range(length // dynamic.size):
        item = stream.read(dynamic.size)
        if len(item) != dynamic.size:
            return False
        tag, flags = dynamic.unpack(item)
        if tag == 0:  # DT_NULL
            return True
        if tag == 0x6FFFFFFB and flags & 0x08000000:  # DT_FLAGS_1 and DF_1_PIE
            return False
    return False


def _native_library(value, binary=None):
    library = Path(value).expanduser().resolve()
    if not library.is_file():
        raise ArtifactError(
            f"Missing DM1 native library: {library}. Run cmake --build build/dm1 "
            "or pass --dm1-library."
        )
    with library.open("rb") as stream:
        if not _is_elf_shared_object(stream):
            raise ArtifactError(f"Expected a DM1 ELF shared object: {library}")
        if binary is not None:
            stream.seek(0)
            with binary.open("rb") as executable:
                left, right = stream.read(20), executable.read(20)
            if left[4:6] != right[4:6] or left[18:20] != right[18:20]:
                raise ArtifactError("DM1 runtime and library ELF architectures differ")
    _check_exports(library)
    return library


def _target(request):
    identity = target_identity(request.target["name"])
    return {
        **request.target,
        "compute_capability": ".".join(map(str, identity.compute_capability)),
        "cuda_arch": identity.cuda_arch,
    }


def build(request, context):
    source = request.source
    plan = ADAPTER.recipe(request.recipe)
    options = request.options
    target = _target(request)
    tp = options.get("dm1_tp", 1)
    mode = options.get("dm1_mode", "cot")
    settings = topology(target["name"], tp, mode)
    cot = mode == "cot"
    cfg = {**_binding(source), **settings}
    out = Path(request.out).expanduser().absolute()
    runtime_path = _runtime_path(options)
    library_path = _library_path(options)
    receipt = BuildResult(
        "planned",
        str(out),
        plan.id,
        target,
        source.identity,
        provenance={
            "runtime_config": cfg,
            "runtime_binary": str(runtime_path),
            "runtime_library": str(library_path),
        },
    )
    if context.dry_run:
        return receipt
    if out.exists() or out.is_symlink():
        raise ArtifactError(f"Refusing to overwrite execution bundle: {out}")
    native = _native_binary(runtime_path)
    library = _native_library(library_path, native)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        assets = {name: contained_file(source.path, name) for name in source.identity["files"]}
        assets[_RUNTIME["executable"]] = native
        assets[_RUNTIME["library"]] = library
        records = {}
        for name, origin in assets.items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, dest)
            records[name] = file_record(dest)
        config = _RUNTIME["config"]
        write_json(stage / config, cfg)
        records[config] = file_record(stage / config)
        manifest = {
            "schema_version": 2,
            "kind": "execution_bundle",
            "family": FAMILY,
            "model_id": source.model_id,
            "variant": source.variant,
            "plan": plan.id,
            "target": target,
            "contract": contract(cot),
            "runtime": _RUNTIME,
            "runtime_config": cfg,
            "source": source.identity,
            "files": records,
        }
        write_json(stage / "manifest.json", manifest)
        load_bundle(stage, require_parity=False)
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    receipt.status = "candidate"
    receipt.pending = ["fixed_input_parity"]
    receipt.components["manifest"] = str(out / "manifest.json")
    return receipt


def validate_bundle(path, manifest):
    """Validate DM1 bindings after the shared loader has checked the file inventory."""
    if manifest.get("schema_version") != 2 or manifest.get("runtime") != _RUNTIME:
        raise ArtifactError("Invalid DM1 v2 runtime contract")
    target = validate_artifact_target(manifest["target"], require_compute_capability=True)
    if target.name not in TARGETS or manifest["target"].get("cuda_arch") != target.cuda_arch:
        raise ArtifactError("Unsupported DM1 target or CUDA architecture")
    recipe = ADAPTER.recipe(manifest.get("plan"))
    if recipe.id != manifest["plan"]:
        raise ArtifactError("DM1 manifest requires a family-qualified plan")
    cfg = manifest.get("runtime_config")
    files = manifest["files"]
    if not set(_RUNTIME.values()).issubset(files):
        raise ArtifactError("Missing inventoried DM1 runtime asset")
    expected = set(METADATA_FILES) | set(_RUNTIME.values())
    for entry in path.rglob("*"):
        relative = entry.relative_to(path)
        if relative.parts[0] == "validation" or relative.as_posix() == "manifest.json":
            continue
        if not entry.is_dir() and relative.as_posix() not in expected:
            raise ArtifactError(f"Unsupported DM1 runtime artifact: {relative}")
    if set(files) != expected:
        raise ArtifactError("Incorrect DM1 native bundle inventory")
    native = _native_binary(contained_file(path, _RUNTIME["executable"]))
    _native_library(contained_file(path, _RUNTIME["library"]), native)
    if not isinstance(cfg, dict) or canonical_digest(cfg) != canonical_digest(
        read_json(contained_file(path, _RUNTIME["config"]))
    ):
        raise ArtifactError("DM1 runtime_config.json differs from manifest")
    for key in ("checkpoint_dir", "infer_preset"):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ArtifactError(f"Missing DM1 runtime_config.{key}")
    checkpoint = Path(cfg["checkpoint_dir"])
    if not checkpoint.is_absolute() or checkpoint.resolve() != checkpoint:
        raise ArtifactError("DM1 checkpoint_dir must be canonical")
    source = resolve(checkpoint, source_uri=cfg["checkpoint_dir"])
    if (manifest.get("model_id"), manifest.get("variant")) != (source.model_id, source.variant):
        raise ArtifactError("Manifest identity differs from the external model")
    binding = manifest.get("source")
    if (
        not isinstance(binding, dict)
        or any(binding.get(k) != v for k, v in source.identity.items() if k != "source_uri")
        or any(files.get(k) != v for k, v in source.identity["files"].items())
        or any(cfg.get(k) != v for k, v in _binding(source).items())
    ):
        raise ArtifactError(
            "External checkpoint metadata, model.safetensors header or size differs"
        )
    io_contract = manifest.get("contract")
    cot = io_contract.get("enable_cot") if isinstance(io_contract, dict) else None
    if type(cot) is not bool or canonical_digest(io_contract) != canonical_digest(contract(cot)):
        raise ArtifactError("DM1 observation or action contract differs")
    ADAPTER.require(
        "inspect-bundle",
        recipe=recipe.id,
        target=target.name,
        model_id=source.model_id,
        variant=source.variant,
    )
    mode = "cot" if cot else "nocot"
    expected = {**_binding(source), **topology(target.name, cfg.get("tp_size"), mode)}
    if canonical_digest(cfg) != canonical_digest(expected):
        raise ArtifactError("DM1 runtime configuration differs from the selected topology")
