"""Build the native TensorRT helper used by PI0.5 Thor execution bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sysconfig

from dexinf.artifacts import hash_file
from dexinf.models.pi05.building.native import SOURCE


def build(out: Path, *, cxx: str = "g++", nvcc: str = "nvcc") -> Path:
    compiler = shutil.which(nvcc)
    if compiler is None:
        raise ValueError("PI0.5 Thor helper requires nvcc to locate the CUDA toolkit")
    cuda = Path(compiler).resolve().parents[1]
    multiarch = sysconfig.get_config_var("MULTIARCH")
    include = Path("/usr/include") / multiarch
    libraries = Path("/usr/lib") / multiarch
    provider = (libraries / "libnvinfer.so.10").resolve(strict=True)
    header = include / "NvInfer.h"
    if not header.is_file():
        raise ValueError(f"PI0.5 Thor requires TensorRT development headers: {header}")
    out.mkdir(parents=True, exist_ok=False)
    library = out / "libpi05-vision-trt.so"
    command = [
        cxx,
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        str(SOURCE / "vision_trt.cc"),
        f"-I{include}",
        f"-I{cuda / 'include'}",
        f"-L{libraries}",
        f"-L{cuda / 'lib64'}",
        "-l:libnvinfer.so.10",
        "-lcudart",
        "-Wl,--no-undefined",
        "-Wl,-rpath,$ORIGIN",
        f"-Wl,-rpath,{libraries}",
        f"-Wl,-rpath,{cuda / 'lib64'}",
        "-o",
        str(library),
    ]
    subprocess.run(command, check=True)
    (out / "build-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scope": "pi05-thor-vision-runtime-build",
                "library_sha256": hash_file(library),
                "provider": str(provider),
                "provider_sha256": hash_file(provider),
                "command": command,
                "source_sha256": {
                    name: hash_file(SOURCE / name) for name in ("vision_trt.cc", "vision_trt.h")
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return library


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    print(build(**vars(args)))
