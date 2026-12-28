"""Build PI0.5 same-process model orchestration against verified stage libraries."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

from dexinf.artifacts import hash_file as sha256
from dexinf.models.pi05.building.native import (
    GEOMETRY_HEADER,
    GEOMETRY_SOURCES,
    STAGES,
    SOURCE,
    native_scope,
    validate_cuda_target,
    validate_prefix_tokens,
    validate_target_contract,
    cuda_product_token,
)
from dexinf.models.pi05.building.stage_api import render_headers
from dexinf.models.pi05.candidate_bundle import _verify_native_build_manifest


def build(out: Path, native: Path, cxx: str, prefix_tokens: int | None = None) -> dict:
    import torch

    if out.exists():
        raise FileExistsError(out)
    for name, content in render_headers().items():
        if not (SOURCE / name).is_file() or (SOURCE / name).read_text() != content:
            raise ValueError(f"Generated PI0.5 ABI declarations differ from stage source: {name}")
    native = native.resolve(strict=True)
    stage_manifest = _verify_native_build_manifest(native)
    if stage_manifest is None:
        raise ValueError("Native PI0.5 build provenance missing")
    cuda_target = validate_cuda_target(stage_manifest.get("target"))
    target_contract = validate_target_contract(cuda_target, stage_manifest.get("target_contract"))
    if stage_manifest.get("scope") != native_scope(cuda_target) or (
        stage_manifest.get("target_contract") is not None
        and stage_manifest["target_contract"] != target_contract
    ):
        raise ValueError("Native PI0.5 CUDA target provenance differs")
    geometry = stage_manifest.get("geometry")
    if geometry is None:
        # A historical manifest can only describe the original 968-token build.
        # The source-hash checks below prevent treating it as compatible after
        # any geometry-dependent source has changed.
        native_prefix_tokens = 968
        legacy_geometry_manifest = True
    else:
        native_prefix_tokens = validate_prefix_tokens(int(geometry["prefix_tokens"]))
        expected_definition = f"PI05_PREFIX_TOKENS={native_prefix_tokens}"
        if (
            geometry.get("compiler_definition") != expected_definition
            or geometry.get("header") != GEOMETRY_HEADER.name
            or geometry.get("header_sha256") != sha256(GEOMETRY_HEADER)
            or geometry.get("dependent_sources") != sorted(GEOMETRY_SOURCES)
            or stage_manifest.get("builder_script_sha256")
            != sha256(Path(__file__).with_name("native.py"))
        ):
            raise ValueError("Native PI0.5 prefix geometry provenance differs")
        legacy_geometry_manifest = False
    if prefix_tokens is not None:
        prefix_tokens = validate_prefix_tokens(prefix_tokens)
        if prefix_tokens != native_prefix_tokens:
            raise ValueError("Requested PI0.5 prefix geometry differs from native build")
    prefix_tokens = native_prefix_tokens
    for name, source, *_ in STAGES:
        entry = stage_manifest["libraries"][name]
        if entry["sha256"] != sha256(native / name) or entry["source_sha256"] != sha256(
            SOURCE / source
        ):
            raise ValueError(f"Linked stage differs from source/build record: {name}")
        if not legacy_geometry_manifest:
            definition = f"-DPI05_PREFIX_TOKENS={prefix_tokens}"
            if definition not in entry.get("command", ()):
                raise ValueError(f"Stage compile geometry flag differs: {name}")
            if source in GEOMETRY_SOURCES:
                dependency = entry.get("geometry_dependencies", {})
                if dependency.get("prefix_tokens") != prefix_tokens or dependency.get(
                    "prefix_geometry_header_sha256"
                ) != sha256(GEOMETRY_HEADER):
                    raise ValueError(f"Stage geometry dependency differs: {name}")
    root = Path(torch.__file__).resolve().parent
    includes = [root / "include", root / "include/torch/csrc/api/include"]
    for path in sorted((root.parent / "nvidia").glob("*/include")):
        includes.append(path)
    from torch.utils.cpp_extension import CUDA_HOME

    cuda_root = Path(CUDA_HOME) if CUDA_HOME else None
    if cuda_root is not None:
        includes.append(cuda_root / "include")
    cuda_major = str(torch.version.cuda).split(".")[0]
    cuda_lib = (
        cuda_root / "lib64"
        if cuda_target == "sm_110" and cuda_root is not None
        else root.parent / "nvidia/cuda_runtime/lib"
    )
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-model-", dir=out.parent) as name:
        work = Path(name)
        library = work / "libpi05-model-libtorch.so"
        command = [
            cxx,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-DPI05_CUDA_ARCH_MAJOR={target_contract['major']}",
            f"-DPI05_CUDA_ARCH_MINOR={target_contract['minor']}",
            f'-DPI05_CUDA_PRODUCT="{cuda_product_token(target_contract)}"',
            f"-DPI05_PREFIX_TOKENS={prefix_tokens}",
            f"-I{SOURCE}",
            *[f"-I{path}" for path in includes],
            str(SOURCE / "model_libtorch.cc"),
            f"-L{root / 'lib'}",
            f"-L{native}",
            "-Wl,-rpath,$ORIGIN",
            f"-Wl,-rpath,{root / 'lib'}",
            f"-Wl,-rpath,{native}",
            "-Wl,--no-as-needed",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-lc10",
            "-lc10_cuda",
            "-ldl",
            f"-L{cuda_lib}",
            f"-Wl,-rpath,{cuda_lib}",
            f"-l:libcudart.so.{cuda_major}",
            *["-l:" + row[0] for row in STAGES],
            "-o",
            str(library),
        ]
        if cuda_target == "sm_110":
            # Jetson's CUDA 13 PyTorch provider can depend on cuDSS installed
            # outside the standard loader directories. Link it explicitly so
            # the model owns its RUNPATH and startup needs no shell override.
            cudss = (
                Path("/usr/lib")
                / sysconfig.get_config_var("MULTIARCH")
                / "libcudss"
                / cuda_major
                / "libcudss.so.0"
            )
            if cudss.is_file():
                command += [str(cudss.resolve()), f"-Wl,-rpath,{cudss.parent}"]
            command.insert(1, "-DPI05_THOR_RUNTIME=1")
            if stage_manifest.get("precision") == "thor_fp8":
                command.insert(1, "-DPI05_THOR_MIXED_MODEL=1")
        with (work / "build.log").open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            sys.stderr.write((work / "build.log").read_text())
            completed.check_returncode()
        linked = subprocess.check_output(["ldd", str(library)], text=True)
        if "not found" in linked or "libpython" in linked:
            raise RuntimeError("PI0.5 model linkage incomplete or includes Python")
        (work / "ldd.txt").write_text(linked)
        record = {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-same-process-libtorch-model-build",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
            "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
            "source_sha256": {
                n: sha256(SOURCE / n)
                for n in (
                    "model_libtorch.cc",
                    "model_libtorch.h",
                    "stage_api.h",
                    "stage_api_extensions.h",
                    "prefix_geometry.h",
                    "vision_trt.h",
                )
            },
            "stage_build_manifest_sha256": sha256(native / "build-manifest.json"),
            "target": cuda_target,
            "target_contract": target_contract,
            "stage_library_sha256": {row[0]: sha256(native / row[0]) for row in STAGES},
            "prefix_geometry": {
                "prefix_tokens": prefix_tokens,
                "compiler_definition": f"PI05_PREFIX_TOKENS={prefix_tokens}",
                "header_sha256": sha256(GEOMETRY_HEADER),
                "native_manifest_was_legacy": legacy_geometry_manifest,
            },
            "library_sha256": sha256(library),
            "builder_sha256": sha256(Path(__file__).resolve()),
            "command": [part.replace(str(work), "<out>") for part in command],
            "no_libpython_dependency": True,
            "gpu_parity_claim": False,
            "limitations": "Prepared-input model build; fixed-input GPU validation is separate. Absolute dependency RPATHs are not a portable execution bundle.",
        }
        (work / "build-manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.rename(work, out)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--prefix-tokens", type=int, choices=(968, 712, 544))
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.native, args.cxx, args.prefix_tokens), indent=2))
