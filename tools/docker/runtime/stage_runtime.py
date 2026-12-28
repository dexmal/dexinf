"""Install runtime bytecode, GPU libraries and their license notices."""

import argparse
import hashlib
import os
from pathlib import Path
import py_compile
import re
import shutil

MODULES = (
    "dexinf/__init__.py",
    "dexinf/artifacts/__init__.py",
    "dexinf/build/__init__.py",
    "dexinf/build/contracts.py",
    "dexinf/build/options.py",
    "dexinf/models/__init__.py",
    "dexinf/models/registry.py",
    "dexinf/models/types.py",
    "dexinf/models/dm1/__init__.py",
    "dexinf/models/dm1/adapter.py",
    "dexinf/models/dm1/bundle.py",
    "dexinf/models/dm1/checkpoint.py",
    "dexinf/models/dm1/source.py",
    "dexinf/models/dm05/__init__.py",
    "dexinf/models/dm05/adapter.py",
    "dexinf/models/pi05/__init__.py",
    "dexinf/models/pi05/adapter.py",
    "dexinf/targets.py",
)
RESOURCES = ("dexinf/targets.json", "dexinf/models/dm1/reference.json")
TOOLS = ("materialize.py", "package_dm1.py")
SHARED_LIBRARY = re.compile(r"(?:lib|nvshmem_)[A-Za-z0-9_.+-]+\.so(?:\.[0-9]+)*")
TORCH_LIBRARIES = (
    "libc10.so",
    "libc10_cuda.so",
    "libcaffe2_nvrtc.so",
    "libgomp.so.1",
    "libtorch_cpu.so",
    "libtorch_cuda.so",
    "libtorch_cuda_linalg.so",
    "libtorch_nvshmem.so",
)


# Redistributable GPU runtime libraries used by Dexinf and LibTorch. Keep
# package-relative paths so LibTorch's RUNPATH and CUDA dlopen still resolve.
PUBLIC_NVIDIA_LIBRARIES = (
    "cublas/lib/libcublas.so.12",
    "cublas/lib/libcublasLt.so.12",
    "cuda_cupti/lib/libcupti.so.12",
    "cuda_nvrtc/lib/libnvrtc-builtins.so.12.8",
    "cuda_nvrtc/lib/libnvrtc.so.12",
    "cuda_runtime/lib/libcudart.so.12",
    "cudnn/lib/libcudnn.so.9",
    "cudnn/lib/libcudnn_adv.so.9",
    "cudnn/lib/libcudnn_cnn.so.9",
    "cudnn/lib/libcudnn_engines_precompiled.so.9",
    "cudnn/lib/libcudnn_engines_runtime_compiled.so.9",
    "cudnn/lib/libcudnn_graph.so.9",
    "cudnn/lib/libcudnn_heuristic.so.9",
    "cudnn/lib/libcudnn_ops.so.9",
    "cufft/lib/libcufft.so.11",
    "cufile/lib/libcufile.so.0",
    "cufile/lib/libcufile_rdma.so.1",
    "curand/lib/libcurand.so.10",
    "cusolver/lib/libcusolver.so.11",
    "cusparse/lib/libcusparse.so.12",
    "cusparselt/lib/libcusparseLt.so.0",
    "nccl/lib/libnccl.so.2",
    "nvjitlink/lib/libnvJitLink.so.12",
    "nvtx/lib/libnvToolsExt.so.1",
)


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    dest.chmod(0o644)


def compile_module(root, relative, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile(
        str(root / relative),
        cfile=str(dest),
        dfile=str(dest),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )


def stage_public_nvidia(root, site, destination, licenses):
    vendor = root / "tools/docker/runtime/licenses"
    for relative in PUBLIC_NVIDIA_LIBRARIES:
        copy(site / "nvidia" / relative, destination / "nvidia" / relative)
    inventory = vendor / "NVSHMEM-3.4.5-cuda12-linux-x86_64.sha256"
    for line in inventory.read_text().splitlines():
        digest, name = line.split()
        if not SHARED_LIBRARY.fullmatch(name):
            raise ValueError(f"Invalid NVSHMEM shared library: {name}")
        relative = Path("nvidia/nvshmem/lib") / name
        with (site / relative).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"NVSHMEM library differs from the NVIDIA 3.4.5 release: {name}")
        copy(site / relative, destination / relative)
    notice = "NVSHMEM-3.4.5-LICENSE.txt"
    copy(vendor / notice, licenses / notice)


def stage_libraries(root, site, destination, licenses, *, public):
    for library in TORCH_LIBRARIES:
        if public and library == "libgomp.so.1":
            continue  # The public image uses its Ubuntu libgomp1 package.
        relative = Path("torch/lib") / library
        copy(site / relative, destination / relative)
    if public:
        stage_public_nvidia(root, site, destination, licenses)
    else:
        nvidia_directories = sorted(site.glob("nvidia/*/lib"))
        if not nvidia_directories:
            raise ValueError("The builder is missing the NVIDIA runtime libraries")
        for library_dir in nvidia_directories:
            for library in sorted(library_dir.iterdir()):
                if SHARED_LIBRARY.fullmatch(library.name):
                    copy(library, destination / library.relative_to(site))
    for pattern in ("torch-*.dist-info", "nvidia_*.dist-info", "nvidia/*"):
        for package in sorted(site.glob(pattern)):
            for license_dir in (package, package / "licenses"):
                if license_dir.is_dir():
                    for notice in sorted(license_dir.iterdir()):
                        if notice.is_file() and notice.name.upper() in {
                            "LICENSE",
                            "LICENSE.TXT",
                            "NOTICE",
                            "NOTICE.TXT",
                        }:
                            copy(notice, licenses / notice.relative_to(site))
    return [destination / "torch/lib", *sorted(destination.glob("nvidia/*/lib"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("builder_venv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    root, builder_venv, output = args.root, args.builder_venv, args.output
    python_dir = output / "python"
    for relative in MODULES:
        compile_module(root, relative, python_dir / (relative + "c"))
    for relative in RESOURCES:
        copy(root / relative, python_dir / relative)
    for tool in TOOLS:
        compile_module(root, f"tools/docker/runtime/{tool}", output / "bin" / (tool + "c"))
    licenses = output / "licenses"
    copy(root / "LICENSE", licenses / "DEXINF-LICENSE")
    (site,) = builder_venv.glob("lib/python*/site-packages")
    paths = stage_libraries(root, site, output / "deps", licenses, public=args.public)
    (output / "dm1-library-path").write_text(os.pathsep.join(map(str, paths)) + "\n")


if __name__ == "__main__":
    main()
