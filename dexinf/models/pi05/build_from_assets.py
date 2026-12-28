"""Build only the Rust PI0.5 executable and bind it to verified native assets.

The input kit contains an already converted base candidate, target-native stage
libraries, three native link inputs, and TensorRT plans/assets.  This command
does not convert weights, compile CUDA stages, calibrate TensorRT, or inherit
validation from a historical execution bundle.
"""

from __future__ import annotations

from contextlib import contextmanager
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sysconfig
import tempfile

from dexinf.artifacts import (
    ArtifactError,
    contained_file,
    hash_file,
    read_json,
    validate_files,
)
from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle
from dexinf.models.pi05.building.auto_build_rust import build_rust, snapshot_workspace
from dexinf.models.pi05.building.execution_bundle import (
    build as assemble,
    linked,
    load_trt_plan,
    verify_trt_plan_composition,
)
from dexinf.models.pi05.building.native import validate_cuda_target, validate_target_contract


EXPECTED_FIELDS = {
    "schema_version",
    "kind",
    "created_at_utc8",
    "model_id",
    "variant",
    "sampling",
    "target",
    "prefix_tokens",
    "candidate",
    "native",
    "plans",
    "provider_contract",
    "historical_execution_manifest_sha256",
    "contains_executable",
    "quality_claim",
    "fixed_input_parity_claim",
    "files",
}
RAW_N1 = {
    "schema_version": 1,
    "mode": "raw_euler_n1",
    "diffusion_steps": 1,
    "current_time": 1.0,
    "target_time": None,
    "velocity_clip": None,
    "internal_action_dim": 32,
    "update": "fp32_separate_mul_add",
}
ABI_HEADERS = (
    "model_libtorch.h",
    "stage_api.h",
    "tokenizer_sentencepiece.h",
    "image_jpeg.c",
)
NATIVE_LIBRARIES = {
    "model": "libpi05-model-libtorch.so",
    "tokenizer": "libpi05-tokenizer.so",
    "jpeg": "libpi05-jpeg.so",
}


def _relative(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ArtifactError(f"Invalid PI0.5 assetkit {label}: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise ArtifactError(f"PI0.5 assetkit {label} must be relative and normalized")
    return value


def _directory(root: Path, relative: object, label: str) -> Path:
    value = _relative(relative, label)
    path = root.joinpath(*PurePosixPath(value).parts)
    current = root
    for part in PurePosixPath(value).parts:
        current /= part
        if current.is_symlink():
            raise ArtifactError(f"PI0.5 assetkit symlink is not portable: {value}")
    if not path.is_dir() or not path.resolve().is_relative_to(root):
        raise ArtifactError(f"Missing or escaping PI0.5 assetkit directory: {value}")
    return path.resolve()


def _check_inventory(root: Path, manifest: dict) -> None:
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ArtifactError(f"PI0.5 assetkit contains a symlink: {path.relative_to(root)}")
    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not path.relative_to(root).as_posix().startswith("validation/")
    }
    metadata_files = {"assetkit.json"}
    checksum_index = root / "SHA256SUMS"
    if checksum_index.is_file():
        metadata_files.add("SHA256SUMS")
    if observed != set(manifest.get("files", {})) | metadata_files:
        raise ArtifactError("PI0.5 assetkit file inventory changed")
    validate_files(root, manifest["files"])
    if checksum_index.is_file():
        # The checksum index covers the manifest and immutable payloads, but
        # not itself; that avoids an impossible checksum self-reference.
        indexed = {
            "assetkit.json": hash_file(root / "assetkit.json"),
            **{name: record["sha256"] for name, record in manifest["files"].items()},
        }
        expected = "".join(f"{digest}  {name}\n" for name, digest in sorted(indexed.items()))
        if checksum_index.read_text() != expected:
            raise ArtifactError("PI0.5 assetkit SHA256SUMS differs from its inventory")


def _materialize_plan(root: Path, manifest: dict, logical: object, backend: str, out: Path) -> Path:
    source = contained_file(root, _relative(logical, f"{backend} plan"))
    plan = read_json(source)
    original_provenance = plan.get("provenance")

    def bind(value: object) -> None:
        if isinstance(value, dict):
            if {"path", "sha256", "size_bytes"}.issubset(value):
                relative = _relative(value["path"], f"{backend} asset path")
                expected = manifest["files"].get(relative)
                if (
                    expected is None
                    or value.get("sha256") != expected.get("sha256")
                    or value.get("size_bytes") != expected.get("size_bytes")
                ):
                    raise ArtifactError(f"PI0.5 {backend} plan asset identity differs: {relative}")
                value["path"] = str(contained_file(root, relative))
            for child in value.values():
                bind(child)
        elif isinstance(value, list):
            for child in value:
                bind(child)

    assets = plan.get("assets")
    if not isinstance(assets, dict):
        raise ArtifactError(f"PI0.5 {backend} plan assets are missing")
    bind(assets)
    if plan.get("provenance") != original_provenance:
        raise ArtifactError(f"PI0.5 {backend} plan provenance changed during rebinding")
    out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return out


def _verify_abi(root: Path, runtime_source: Path, manifest: dict) -> None:
    relative = "proof/historical-rust-build.json"
    if relative not in manifest["files"]:
        raise ArtifactError("PI0.5 assetkit lacks historical Rust ABI provenance")
    historical = read_json(contained_file(root, relative)).get("source_files", {})
    for name in ABI_HEADERS:
        key = f"runtime/native/pi05/{name}"
        current = runtime_source / key
        if historical.get(key) != hash_file(current):
            raise ArtifactError(f"Current Rust source and historical PI0.5 ABI differ: {name}")


def _verify_native_inputs(root: Path, manifest: dict, candidate: Path) -> dict[str, Path]:
    native = manifest.get("native")
    if not isinstance(native, dict) or set(native) != set(NATIVE_LIBRARIES):
        raise ArtifactError("PI0.5 assetkit native input roles differ")
    directories = {
        role: _directory(
            root,
            native[role].get("path") if isinstance(native[role], dict) else None,
            f"native {role}",
        )
        for role in NATIVE_LIBRARIES
    }
    stage_path = candidate / "native/build-manifest.json"
    stage = read_json(stage_path)
    target = validate_cuda_target(stage.get("target"))
    contract = validate_target_contract(target, stage.get("target_contract"))
    geometry = stage.get("geometry", {})
    if (
        target != "sm_89"
        or contract.get("compute_capability") != "8.9"
        or geometry.get("prefix_tokens") != 544
    ):
        raise ArtifactError("PI0.5 assetkit native target or prefix geometry differs")
    model = read_json(contained_file(directories["model"], "build-manifest.json"))
    if (
        model.get("stage_build_manifest_sha256") != hash_file(stage_path)
        or model.get("prefix_geometry", {}).get("prefix_tokens") != 544
        or model.get("target", target) != target
        or (model.get("target_contract") is not None and model["target_contract"] != contract)
    ):
        raise ArtifactError("PI0.5 assetkit model/stage binding differs")
    stage_hashes = model.get("stage_library_sha256")
    if not isinstance(stage_hashes, dict) or set(stage_hashes) != set(stage["libraries"]):
        raise ArtifactError("PI0.5 assetkit model stage inventory differs")
    for name, digest in stage_hashes.items():
        if hash_file(contained_file(candidate / "native", name)) != digest:
            raise ArtifactError(f"PI0.5 assetkit model stage bytes differ: {name}")
    for role, library in NATIVE_LIBRARIES.items():
        build = read_json(contained_file(directories[role], "build-manifest.json"))
        if build.get("library_sha256") != hash_file(contained_file(directories[role], library)):
            raise ArtifactError(f"PI0.5 assetkit native build record differs: {role}")
    return directories


def validate_assetkit(inputs: Path, runtime_source: Path, plan_out: Path) -> dict:
    """Fully validate immutable inputs and materialize private absolute plans."""
    root = Path(inputs).resolve(strict=True)
    runtime_source = Path(runtime_source).resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise ArtifactError("PI0.5 assetkit must be a regular directory")
    manifest = read_json(contained_file(root, "assetkit.json"))
    if (
        set(manifest) != EXPECTED_FIELDS
        or manifest.get("schema_version") != 1
        or manifest.get("kind") != "pi05-rust-build-input-kit"
        or manifest.get("model_id") != "pi05-libero"
        or manifest.get("variant") != "base"
        or manifest.get("sampling") != RAW_N1
        or manifest.get("target") != {"name": "nvidia/rtx4090d", "compute_capability": "8.9"}
        or manifest.get("prefix_tokens") != 544
        or manifest.get("contains_executable") is not False
        or manifest.get("quality_claim") is not False
        or manifest.get("fixed_input_parity_claim") is not False
    ):
        raise ArtifactError("PI0.5 assetkit contract differs")
    _check_inventory(root, manifest)
    if any(
        re.fullmatch(r"(?:dexinf|dexinfer(?:-native|-server)?)", Path(name).name)
        for name in manifest["files"]
    ):
        raise ArtifactError("PI0.5 assetkit must not contain a runtime executable")

    candidate_record = manifest.get("candidate")
    if not isinstance(candidate_record, dict) or set(candidate_record) != {
        "path",
        "content_sha256",
        "manifest_sha256",
        "source_model_sha256",
        "effective_weight_sha256",
    }:
        raise ArtifactError("PI0.5 assetkit candidate identity differs")
    candidate = _directory(root, candidate_record["path"], "candidate")
    candidate_manifest = verify_candidate_bundle(candidate)
    if (
        candidate_manifest["content_sha256"] != candidate_record["content_sha256"]
        or hash_file(candidate / "manifest.json") != candidate_record["manifest_sha256"]
        or candidate_manifest["source_model_sha256"] != candidate_record["source_model_sha256"]
        or candidate_manifest["effective_weight_sha256"]
        != candidate_record["effective_weight_sha256"]
    ):
        raise ArtifactError("PI0.5 assetkit candidate manifest differs")

    _verify_abi(root, runtime_source, manifest)
    native = _verify_native_inputs(root, manifest, candidate)
    plans = manifest.get("plans")
    if not isinstance(plans, dict) or set(plans) != {"vision", "prefix"}:
        raise ArtifactError("PI0.5 assetkit TRT plan roles differ")
    plan_out.mkdir(parents=True)
    materialized_paths = {
        backend: _materialize_plan(
            root, manifest, plans[backend], backend, plan_out / f"{backend}.json"
        )
        for backend in ("vision", "prefix")
    }
    loaded = {
        backend: load_trt_plan(path, backend, candidate_manifest)
        for backend, path in materialized_paths.items()
    }
    verify_trt_plan_composition(loaded, candidate, candidate_manifest)
    for role in ("helper", "provider"):
        if loaded["vision"]["assets"][role]["sha256"] != loaded["prefix"]["assets"][role]["sha256"]:
            raise ArtifactError(f"PI0.5 TRT plans require different {role} bytes")
    provider_contract = read_json(
        contained_file(root, _relative(manifest["provider_contract"], "provider contract"))
    )
    if (
        provider_contract.get("schema_version") != 1
        or provider_contract.get("kind") != "pi05-external-provider-requirements"
    ):
        raise ArtifactError("PI0.5 assetkit provider contract differs")
    return {
        "root": root,
        "manifest": manifest,
        "candidate": candidate,
        "candidate_manifest": candidate_manifest,
        "native": native,
        "plans": materialized_paths,
    }


@contextmanager
def _provider_environment(directories: list[Path]):
    original = os.environ.get("LD_LIBRARY_PATH")
    resolved = []
    for directory in directories:
        path = Path(directory).resolve(strict=True)
        if not path.is_dir():
            raise ArtifactError(f"PI0.5 provider path is not a directory: {path}")
        resolved.append(str(path))
    if resolved:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(resolved))
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = original


def _discover_python_provider_dirs() -> list[Path]:
    """Locate pinned wheel providers without importing Torch, Pillow or CUDA."""
    required = {"torch": {"2.7.1", "2.7.1+cu126"}, "Pillow": {"11.2.1"}}
    distributions = {}
    for package, versions in required.items():
        try:
            distribution = metadata.distribution(package)
        except metadata.PackageNotFoundError as error:
            raise ArtifactError(
                f"Pinned PI0.5 provider package is unavailable: {package}"
            ) from error
        if distribution.version not in versions:
            raise ArtifactError(
                f"Pinned PI0.5 provider differs: expected {package} in {sorted(versions)}, "
                f"found {distribution.version}"
            )
        distributions[package] = distribution

    torch_root = Path(distributions["torch"].locate_file("")).resolve(strict=True)
    version_source = torch_root / "torch/version.py"
    if not version_source.is_file():
        raise ArtifactError("Installed Torch lacks torch/version.py provider identity")
    version_text = version_source.read_text()
    if not re.search(
        r"^__version__\s*=\s*['\"]2\.7\.1\+cu126['\"]", version_text, re.MULTILINE
    ) or not re.search(r"^cuda(?:\s*:[^=]+)?\s*=\s*['\"]12\.6['\"]", version_text, re.MULTILINE):
        raise ArtifactError("Pinned PI0.5 provider requires the Torch 2.7.1+cu126 wheel")

    roots = {
        torch_root,
        Path(distributions["Pillow"].locate_file("")).resolve(strict=True),
        Path(sysconfig.get_paths()["purelib"]).resolve(strict=True),
    }
    torch_dirs = [root / "torch/lib" for root in roots if (root / "torch/lib").is_dir()]
    pillow_dirs = [path for root in roots for path in root.glob("[Pp]illow.libs") if path.is_dir()]
    if len({path.resolve() for path in torch_dirs}) != 1:
        raise ArtifactError("Expected one installed Torch provider directory")
    if len({path.resolve() for path in pillow_dirs}) != 1:
        raise ArtifactError("Expected one installed Pillow provider directory")
    nvidia_dirs = [
        path for root in roots for path in (root / "nvidia").glob("*/lib") if path.is_dir()
    ]
    if not nvidia_dirs:
        raise ArtifactError("Pinned CUDA wheel provider directories are unavailable")
    ordered = [*torch_dirs, *sorted(nvidia_dirs), *pillow_dirs]
    return list(dict.fromkeys(path.resolve(strict=True) for path in ordered))


def discover_provider_library_path() -> str:
    """Return the verified host-provider search path for source-built bundles."""
    return os.pathsep.join(str(path) for path in _discover_python_provider_dirs())


def _preflight_native_providers(native: dict[str, Path], directories: list[Path]) -> None:
    searched = os.pathsep.join(str(path) for path in directories)
    for role, directory in native.items():
        library = contained_file(directory, NATIVE_LIBRARIES[role])
        completed = subprocess.run(
            ["ldd", str(library)], text=True, capture_output=True, check=False
        )
        output = completed.stdout + completed.stderr
        missing = sorted(set(re.findall(r"^\s*(\S+) => not found\s*$", output, re.MULTILINE)))
        python = sorted(set(re.findall(r"^\s*(libpython\S+)", output, re.MULTILINE)))
        if completed.returncode or missing or python:
            problems = [
                *(f"missing {name}" for name in missing),
                *(f"forbidden {name}" for name in python),
            ]
            if completed.returncode and not problems:
                problems.append(f"ldd exited {completed.returncode}")
            raise ArtifactError(
                f"PI0.5 {role} provider preflight failed ({', '.join(problems)}); "
                f"searched LD_LIBRARY_PATH={searched}"
            )
        # Retain the assembler's exact numerical-prefix and libpython gate.
        linked(library)


def build_from_assets(
    inputs: Path,
    runtime_source: Path,
    out: Path,
    *,
    cargo: str = "cargo",
    offline: bool = False,
    scratch_parent: Path | None = None,
    provider_lib_dirs: list[Path] | None = None,
    nvrtc_lib_dir: Path | None = None,
    bundle_providers: bool = False,
    provider_license_dir: Path | None = None,
) -> dict:
    runtime_source = Path(runtime_source).resolve(strict=True)
    inputs = Path(inputs).resolve(strict=True)
    out = Path(out).absolute()
    if out.exists():
        raise FileExistsError(out)
    if out == inputs or inputs in out.parents:
        raise ArtifactError("PI0.5 output cannot be inside the input kit")
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch_parent = Path(scratch_parent).resolve(strict=True) if scratch_parent else out.parent
    if not scratch_parent.is_dir():
        raise ArtifactError("PI0.5 scratch parent must be a directory")
    supplied_providers = provider_lib_dirs or []
    if bundle_providers and len(supplied_providers) != 1:
        raise ArtifactError(
            "Bundled PI0.5 providers require exactly one explicit flat --provider-lib-dir"
        )
    external_providers = (
        supplied_providers if supplied_providers else _discover_python_provider_dirs()
    )
    with tempfile.TemporaryDirectory(prefix=".pi05-assets-build-", dir=scratch_parent) as temporary:
        work = Path(temporary)
        validated = validate_assetkit(inputs, runtime_source, work / "plans")
        internal_link_dirs = [
            validated["candidate"] / "native",
            *validated["native"].values(),
        ]
        # Historical native inputs have $ORIGIN first but may also retain old
        # absolute RUNPATH diagnostics.  Resolve them only through the kit and
        # explicit/current host providers; never recreate historical paths.
        with _provider_environment(internal_link_dirs + external_providers):
            _preflight_native_providers(
                validated["native"], internal_link_dirs + external_providers
            )
            workspace = work / "workspace"
            inventory = snapshot_workspace(runtime_source, workspace)
            rust_record = build_rust(
                workspace,
                validated["native"]["model"],
                validated["native"]["tokenizer"],
                validated["native"]["jpeg"],
                cargo=cargo,
                offline=offline,
                source_inventory=inventory,
            )
        # At assembly the binary has moved under <bundle>/runtime/bin, so its
        # $ORIGIN/../lib must select the freshly copied PI0.5 DSOs.  Do not let
        # the kit's link-input directories override those bytes.
        with _provider_environment(external_providers):
            result = assemble(
                validated["candidate"],
                validated["native"]["model"],
                validated["native"]["tokenizer"],
                validated["native"]["jpeg"],
                workspace / "target/release/dexinf",
                out,
                nvrtc_lib_dir=nvrtc_lib_dir,
                rust_build_record=rust_record,
                vision_trt_plan=validated["plans"]["vision"],
                prefix_trt_plan=validated["plans"]["prefix"],
                sampling_mode="raw_euler_n1",
                bundle_providers=bundle_providers,
                provider_source_dir=(external_providers[0] if bundle_providers else None),
                provider_license_dir=provider_license_dir,
            )
    return {
        **result,
        "input_assetkit_sha256": hash_file(inputs / "assetkit.json"),
        "sampling_mode": "raw_euler_n1",
        "compiled_scope": "rust-dexinf-only",
    }
