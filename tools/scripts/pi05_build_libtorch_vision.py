"""Build the same-process PI0.5 LibTorch vision ABI and standalone probe.

Python is used only to locate the installed LibTorch headers, libraries and
ABI. The resulting probe executes without a Python interpreter. This stage
does not yet build a full PI0.5 policy or register a Rust model factory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(out: Path, cxx: str, source: Path) -> dict:
    import torch

    if out.exists():
        raise FileExistsError(out)
    if torch.version.cuda is None:
        raise ValueError("PI0.5 vision needs a CUDA LibTorch distribution")
    torch_root = Path(torch.__file__).resolve().parent
    library_root = torch_root / "lib"
    source_names = ("vision_libtorch.cc", "vision_libtorch.h", "vision_libtorch_probe.cc")
    for name in source_names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    common = [cxx, "-std=c++17", "-O2", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-libtorch-", dir=out.parent) as name:
        work = Path(name)
        library = work / "libpi05-vision-libtorch.so"
        probe = work / "pi05-vision-probe"
        commands = [
            common
            + [
                "-fPIC",
                "-shared",
                f"-I{torch_root / 'include'}",
                f"-I{torch_root / 'include/torch/csrc/api/include'}",
                str(source / "vision_libtorch.cc"),
                f"-L{library_root}",
                f"-Wl,-rpath,{library_root}",
                "-Wl,--no-as-needed",
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_cuda",
                "-lc10",
                "-lc10_cuda",
                "-o",
                str(library),
            ],
            common
            + [
                str(source / "vision_libtorch_probe.cc"),
                f"-L{work}",
                "-Wl,-rpath,$ORIGIN",
                "-lpi05-vision-libtorch",
                "-o",
                str(probe),
            ],
        ]
        with (work / "build.log").open("w") as log:
            for command in commands:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        linked = subprocess.check_output(["ldd", str(probe)], text=True)
        if "not found" in linked or "libpython" in linked:
            raise RuntimeError("LibTorch probe has missing or Python-linked dependencies")
        (work / "ldd.txt").write_text(linked)
        record = {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-same-process-libtorch-vision-build",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cxx11_abi": abi,
            "libtorch_root": str(torch_root),
            "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
            "source_sha256": {name: sha256(source / name) for name in source_names},
            "builder_sha256": sha256(Path(__file__).resolve()),
            "commands": [
                [part.replace(str(work), "<out>") for part in command] for command in commands
            ],
            "artifacts": {
                p.name: {"sha256": sha256(p), "size_bytes": p.stat().st_size}
                for p in (library, probe)
            },
            "libtorch_libraries": {
                name: sha256(library_root / name)
                for name in (
                    "libtorch.so",
                    "libtorch_cpu.so",
                    "libtorch_cuda.so",
                    "libc10.so",
                    "libc10_cuda.so",
                )
            },
            "no_libpython_dependency": True,
            "limitations": "Build only. GPU parity is a separate gate. Uses the recorded installed LibTorch path through RPATH; this is not yet a portable execution bundle or a full Rust model.",
        }
        (work / "build-manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.rename(work, out)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[2] / "runtime/native/pi05"
    )
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.cxx, args.source.resolve()), indent=2))
