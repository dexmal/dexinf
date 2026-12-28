"""Build the isolated PI0.5 TensorRT vision C helper and record provenance."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def run(args: argparse.Namespace) -> dict:
    source = args.source.resolve(strict=True)
    header = source.with_name("vision_trt.h").resolve(strict=True)
    trt_header = (args.trt_include / "NvInferVersion.h").resolve(strict=True)
    trt_library = (args.trt_lib / "libnvinfer.so.10").resolve(strict=True)
    cuda_header = (args.cuda / "include/cuda_runtime_api.h").resolve(strict=True)
    cuda_library = (args.cuda / "lib64/libcudart.so").resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    target = args.out / "libpi05-vision-trt.so"
    command = [
        args.cxx,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        str(source),
        "-I",
        str(source.parent),
        "-I",
        str(args.trt_include),
        "-I",
        str(args.cuda / "include"),
        "-L",
        str(args.trt_lib),
        "-L",
        str(args.cuda / "lib64"),
        "-l:libnvinfer.so.10",
        "-lcudart",
        "-Wl,--no-undefined",
        "-Wl,-z,defs",
        "-Wl,-z,now",
        f"-Wl,-rpath,{args.trt_lib}",
        f"-Wl,-rpath,{args.cuda / 'lib64'}",
        "-o",
        str(target),
    ]
    process = subprocess.run(command, text=True, capture_output=True)
    (args.out / "build.stdout").write_text(process.stdout)
    (args.out / "build.stderr").write_text(process.stderr)
    if process.returncode:
        raise RuntimeError(f"vision TRT helper build failed: {process.stderr[-4000:]}")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(target)], text=True)
    required = {
        "pi05_vision_trt_create",
        "pi05_vision_trt_enqueue",
        "pi05_vision_trt_info",
        "pi05_vision_trt_destroy",
        "pi05_vision_trt_last_error",
        "pi05_prefix_trt_create",
        "pi05_prefix_trt_enqueue",
        "pi05_prefix_trt_info",
        "pi05_prefix_trt_destroy",
        "pi05_prefix_trt_last_error",
    }
    missing = {name for name in required if name not in symbols}
    if missing:
        raise RuntimeError(f"vision TRT helper ABI is incomplete: {sorted(missing)}")
    dynamic = subprocess.check_output(["readelf", "-d", str(target)], text=True)
    loaded_trt = ctypes.CDLL(str(trt_library))
    loaded_trt.getInferLibVersion.restype = ctypes.c_int
    runtime_trt_version = int(loaded_trt.getInferLibVersion())
    try:
        import tensorrt

        python_trt_version = tensorrt.__version__
    except ImportError:
        python_trt_version = None
    version_text = trt_header.read_text()

    def macro(name: str) -> int:
        match = re.search(rf"^#define {name} (\d+)$", version_text, re.MULTILINE)
        if match is None:
            raise ValueError(f"TensorRT header lacks {name}")
        return int(match.group(1))

    report = {
        "created_at_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "pi05-vision-trt-isolated-helper-build",
        "command": command,
        "builder_sha256": digest(Path(__file__).resolve()),
        "source_sha256": digest(source),
        "header_sha256": digest(header),
        "output": str(target),
        "output_sha256": digest(target),
        "trt_header": str(trt_header),
        "trt_header_sha256": digest(trt_header),
        "trt_library": str(trt_library),
        "trt_library_sha256": digest(trt_library),
        "cuda_header": str(cuda_header),
        "cuda_header_sha256": digest(cuda_header),
        "cuda_library": str(cuda_library),
        "cuda_library_sha256": digest(cuda_library),
        "compiled_tensorrt": {
            "major": macro("TRT_MAJOR_ENTERPRISE"),
            "minor": macro("TRT_MINOR_ENTERPRISE"),
            "patch": macro("TRT_PATCH_ENTERPRISE"),
            "build": macro("TRT_BUILD_ENTERPRISE"),
        },
        "runtime_getInferLibVersion": runtime_trt_version,
        "python_tensorrt_version": python_trt_version,
        "header_runtime_version_note": (
            "NVIDIA 10.16.0.72 public C++ headers linked to the engine-builder "
            "wheel's libnvinfer runtime; runtime package reports 10.16.1.11 "
            "and getInferLibVersion reports 101601. Engine compatibility "
            "requires a deserialize/enqueue smoke, not matching SONAME alone."
        ),
        "abi_symbols": sorted(required),
        "dynamic_section": dynamic.splitlines(),
        "gpu_used": False,
        "quality_claim": False,
    }
    (args.out / "build-manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(target),
                "sha256": report["output_sha256"],
                "compiled_tensorrt": report["compiled_tensorrt"],
                "runtime_getInferLibVersion": runtime_trt_version,
                "python_tensorrt_version": python_trt_version,
            }
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--trt-include", type=Path, required=True)
    parser.add_argument("--trt-lib", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    run(parser.parse_args())
