"""Build and inventory the 16 PI0.5 CUDA stage libraries for a pinned GPU ISA."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dexinf.artifacts import hash_file as sha256

from dexinf.models.pi05.native_contract import (
    CUDA_TARGETS,
    EXTRA_REQUIRED_SYMBOLS,
    GEOMETRY_SOURCES,
    HOPPER_PRODUCTS,
    NATIVE_FILES,
    STAGES,
    cuda_product_token,
    cuda_target_contract,
    native_scope,
    validate_cuda_target,
    validate_target_contract,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "runtime/native/pi05"
GEOMETRY_HEADER = SOURCE / "prefix_geometry.h"

FP8_SOURCES = frozenset(
    f"{family}_{stage}.cu"
    for family in ("prefix", "expert")
    for stage in ("qkv", "attention_output", "mlp")
)
SHARED_CUDA = ROOT / "runtime/native/common/cuda"
SHARED_FP8_SOURCES = (
    SHARED_CUDA / "src/cublaslt_handle.cpp",
    SHARED_CUDA / "src/scaled_gemm.cpp",
)
SHARED_FP8_HEADERS = (
    SHARED_CUDA / "include/dexinf/cuda/cublaslt_handle.h",
    SHARED_CUDA / "include/dexinf/cuda/context.h",
    SHARED_CUDA / "include/dexinf/cuda/scaled_gemm.h",
)


def resolve_cuda_target(arch: str | None, cuda_target: str | None) -> str:
    """Resolve the legacy architecture selector and explicit CUDA target."""
    arch_target = validate_cuda_target(f"sm_{arch}") if arch is not None else None
    target = validate_cuda_target(cuda_target) if cuda_target is not None else arch_target
    if arch_target is not None and target != arch_target:
        raise ValueError("PI0.5 --arch and --cuda-target must select the same GPU ISA")
    return target or "sm_89"


def validate_target(arch: str, precision: str) -> None:
    if arch not in ("89", "90", "110") or precision not in ("bf16", "fp8", "thor_fp8"):
        raise ValueError("PI0.5 supports arch 89/90/110 and precision bf16/fp8/thor_fp8")
    if precision in ("fp8", "thor_fp8") and arch != "110":
        raise ValueError("PI0.5 FP8 requires Thor --arch 110")


def source_files(stage, precision: str) -> tuple[Path, ...]:
    source = stage[1]
    paths = (SOURCE / source,)
    if source.startswith("prefix_") or source == "expert_attention.cu":
        paths += (SOURCE / "prefix_geometry.h",)
    if source == "prefix_attention.cu" and precision == "thor_fp8":
        paths += (SOURCE / "thor_attention_fa2.cu",)
    if source == "expert_attention.cu" and precision == "thor_fp8":
        paths += (
            SOURCE / "expert_attention_tensorcore.cuh",
            Path(__file__).with_name("expert_attention.py"),
        )
    if source in FP8_SOURCES:
        paths += (SOURCE / "linear.cuh",)
        if precision == "thor_fp8" and source.startswith("expert_"):
            paths += (SOURCE / "int8.cuh", SOURCE / "thor_w8a8.cu")
        elif precision in ("fp8", "thor_fp8"):
            paths += (SOURCE / "scaled_gemm.cuh",) + SHARED_FP8_SOURCES + SHARED_FP8_HEADERS
            if precision == "thor_fp8" and source == "prefix_mlp.cu":
                paths += (SOURCE / "nvfp4.cuh",)
    return paths


def validate_prefix_tokens(prefix_tokens: int, *, arch: str = "89") -> int:
    if prefix_tokens not in (968, 712, 544, 522):
        raise ValueError("PI0.5 prefix tokens must be 968, 712, 544, or 522")
    if arch == "110" and prefix_tokens not in (968, 522):
        raise ValueError(
            "PI0.5 Thor prefix tokens require the default 968-token or 522-token bucket"
        )
    return prefix_tokens


def validate_expert_packed_qkv(value: int) -> int:
    if value not in (0, 1):
        raise ValueError("PI0.5 expert packed QKV must be 0 or 1")
    return value


def command_for(
    stage,
    output: Path,
    nvcc: str,
    cxx: str,
    prefix_tokens: int = 968,
    expert_packed_qkv: int = 0,
    prefix_mlp_lt: int = 0,
    cuda_target: str | None = None,
    *,
    arch: str | None = None,
    precision: str = "bf16",
    flashrt_root: Path | None = None,
) -> list[str]:
    cuda_target = resolve_cuda_target(arch, cuda_target)
    arch = cuda_target[3:]
    validate_target(arch, precision)
    prefix_tokens = validate_prefix_tokens(prefix_tokens, arch=arch)
    expert_packed_qkv = validate_expert_packed_qkv(expert_packed_qkv)
    if prefix_mlp_lt not in (0, 1) or (prefix_mlp_lt and prefix_tokens != 712):
        raise ValueError("Selected prefix MLP cuBLASLt requires 712-token geometry")
    if prefix_mlp_lt and cuda_target != "sm_89":
        raise ValueError("Selected prefix MLP cuBLASLt recipe is validated only for sm_89")
    if expert_packed_qkv and arch == "110":
        raise ValueError("PI0.5 packed QKV requires SM89 or SM90")
    name, source, _symbol, libraries = stage
    input_path = SOURCE / source
    geometry = [f"-DPI05_PREFIX_TOKENS={prefix_tokens}", f"-I{SOURCE}"]
    if source == "expert_qkv.cu":
        geometry.insert(1, f"-DPI05_EXPERT_PACKED_QKV={expert_packed_qkv}")
    if source == "prefix_mlp.cu":
        geometry.insert(1, f"-DPI05_PREFIX_MLP_LT={prefix_mlp_lt}")
    if source.endswith(".cc"):
        return [
            cxx,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            *geometry,
            str(input_path),
            "-o",
            str(output),
        ]
    command = [
        nvcc,
        "-std=c++17",
        "-O3",
        "-Xcompiler=-fPIC",
        "--shared",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        *geometry,
        str(input_path),
    ]
    if arch == "110":
        # FP8, NVFP4 and INT8 stages instantiate different pi05::LinearSet
        # implementations with identical C++ symbol names. Bind each stage's
        # own definitions when all libraries are linked into the Rust process.
        command += ["-Xlinker=-Bsymbolic"]
    if arch == "110" and source in ("action_projection.cu", "conditioning.cu"):
        command += ["-DPI05_THOR_RUNTIME=1"]
    if precision in ("fp8", "thor_fp8") and source in FP8_SOURCES:
        command += ["-DPI05_THOR_FP8=1"]
        if precision != "thor_fp8" or not source.startswith("expert_"):
            command += ["-I" + str(SHARED_CUDA / "include"), *map(str, SHARED_FP8_SOURCES)]
            libraries = "cublasLt"
        if precision == "thor_fp8":
            if source.startswith("expert_"):
                command += ["-DPI05_THOR_INT8=1", "--use_fast_math", str(SOURCE / "thor_w8a8.cu")]
            elif source == "prefix_mlp.cu":
                command += ["-DPI05_THOR_NVFP4=1", "--use_fast_math"]
            elif source == "prefix_qkv.cu":
                command += ["-DPI05_THOR_FUSED_QKV=1"]
    if precision == "thor_fp8" and source == "prefix_attention.cu":
        libraries = "none"
        if flashrt_root is None:
            raise ValueError("Thor mixed precision requires --flashrt-root")
        fa2 = flashrt_root / "csrc/attention/flash_attn_2_src"
        command += [
            "-DPI05_THOR_FA2=1",
            "--expt-relaxed-constexpr",
            "--use_fast_math",
            "-I" + str(fa2),
            "-I" + str(fa2 / "cutlass/include"),
            str(SOURCE / "thor_attention_fa2.cu"),
        ]
    if precision == "thor_fp8" and source == "expert_attention.cu":
        command += [
            "-DPI05_THOR_EXPERT_ATTN=1",
            "-I" + str(output.parent / "expert-attention-aot"),
            "-lcuda",
        ]
    if libraries == "cublasLt":
        command += ["-lcublasLt", "-lcublas", "-lcuda"]
    elif libraries == "cublas":
        command.append("-lcublas")
    return command + ["-o", str(output)]


def run(
    out: Path,
    *,
    nvcc: str,
    cxx: str,
    builder_image_id: str | None,
    dry_run: bool,
    prefix_tokens: int = 968,
    expert_packed_qkv: int = 0,
    prefix_mlp_lt: int = 0,
    arch: str | None = None,
    precision: str = "bf16",
    flashrt_root: Path | None = None,
    cuda_target: str | None = None,
    gpu_product: str | None = None,
) -> dict:
    cuda_target = resolve_cuda_target(arch, cuda_target)
    arch = cuda_target[3:]
    validate_target(arch, precision)
    prefix_tokens = validate_prefix_tokens(prefix_tokens, arch=arch)
    expert_packed_qkv = validate_expert_packed_qkv(expert_packed_qkv)
    target_contract = cuda_target_contract(cuda_target, gpu_product)
    from dexinf.models.registry import get_adapter

    get_adapter("pi05").require(
        "build-native-stages",
        recipe="pi05/bf16_mixed",
        target=target_contract["name"],
        model_id="pi05-libero",
    )
    if out.exists():
        raise FileExistsError(f"PI0.5 native output already exists: {out}")
    for stage in STAGES:
        for path in source_files(stage, precision):
            if not path.is_file():
                raise FileNotFoundError(path)
    planned = [
        command_for(
            stage,
            Path("<out>") / stage[0],
            nvcc,
            cxx,
            arch=arch,
            precision=precision,
            prefix_tokens=prefix_tokens,
            flashrt_root=flashrt_root,
            expert_packed_qkv=expert_packed_qkv,
            prefix_mlp_lt=prefix_mlp_lt,
        )
        for stage in STAGES
    ]
    if dry_run:
        return {
            "status": "planned",
            "commands": planned,
            "library_count": len(STAGES),
            "target": f"sm_{arch}",
            "target_contract": target_contract,
            "precision": precision,
            "prefix_tokens": prefix_tokens,
            "expert_packed_qkv": expert_packed_qkv,
            "prefix_mlp_lt": prefix_mlp_lt,
            "geometry_header_sha256": sha256(GEOMETRY_HEADER),
        }
    versions = {
        "nvcc": subprocess.check_output([nvcc, "--version"], text=True).strip(),
        "cxx": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
    }
    external_headers = {}
    if precision == "thor_fp8":
        fa2 = flashrt_root / "csrc/attention/flash_attn_2_src"
        if not (fa2 / "flash_attn/flash_fwd_kernel.h").is_file():
            raise FileNotFoundError(fa2 / "flash_attn/flash_fwd_kernel.h")
        external_headers = {
            str(path.relative_to(fa2)): sha256(path)
            for path in sorted(fa2.rglob("*"))
            if path.suffix in (".h", ".hpp", ".cuh")
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-native-", dir=out.parent) as name:
        build_root = Path(name)
        records = {}
        attention_aot = None
        if precision == "thor_fp8":
            from dexinf.models.pi05.building.expert_attention import build as build_attention

            attention_aot = build_attention(
                build_root / "expert-attention-aot", prefix_tokens, nvcc=nvcc
            )
        for stage in STAGES:
            library, source, symbol, _link = stage
            destination = build_root / library
            command = command_for(
                stage,
                destination,
                nvcc,
                cxx,
                arch=arch,
                precision=precision,
                prefix_tokens=prefix_tokens,
                flashrt_root=flashrt_root,
                expert_packed_qkv=expert_packed_qkv,
                prefix_mlp_lt=prefix_mlp_lt,
            )
            subprocess.run(command, check=True, cwd=ROOT)
            exported = subprocess.check_output(
                ["nm", "-D", "--defined-only", str(destination)], text=True
            )
            exported_symbols = {line.split()[-1] for line in exported.splitlines() if line.split()}
            required_symbols = (symbol, *EXTRA_REQUIRED_SYMBOLS.get(library, ()))
            if arch == "110" and source == "action_projection.cu":
                required_symbols += ("pi05_action_projection_has_persistent_workspace",)
            if arch == "110" and source == "conditioning.cu":
                required_symbols += (
                    "pi05_policy_graph_create",
                    "pi05_policy_graph_run",
                    "pi05_policy_graph_destroy",
                )
            if source in FP8_SOURCES:
                required_symbols += ("pi05_native_precision",)
            if precision == "thor_fp8" and source in ("expert_qkv.cu", "expert_mlp.cu"):
                required_symbols += (f"pi05_{source[:-3]}_run_residual_adarms_device",)
                if source == "expert_qkv.cu":
                    required_symbols += ("pi05_expert_qkv_run_adarms_device",)
            if precision == "thor_fp8" and source == "expert_attention.cu":
                required_symbols += (
                    "pi05_expert_attention_run_tensorcore_device",
                    "pi05_expert_attention_bind_prefix_device",
                )
            if precision == "thor_fp8" and source == "expert_attention_output.cu":
                required_symbols += ("pi05_expert_attention_output_run_projection_device",)
            if precision == "thor_fp8" and source == "prefix_mlp.cu":
                required_symbols += (
                    "pi05_prefix_mlp_set_norm",
                    "pi05_prefix_mlp_run_norm_device",
                    "pi05_prefix_mlp_quantization_scales",
                )
            for required in required_symbols:
                if required not in exported_symbols:
                    raise RuntimeError(f"PI0.5 native ABI missing: {library}:{required}")
            records[library] = {
                "source": source,
                "source_sha256": sha256(SOURCE / source),
                "source_files": {
                    str(path.relative_to(ROOT)): sha256(path)
                    for path in source_files(stage, precision)
                },
                "precision": precision if source in FP8_SOURCES else "reference",
                "sha256": sha256(destination),
                "size_bytes": destination.stat().st_size,
                "required_symbol": symbol,
                "required_symbols": list(required_symbols),
                "command": [
                    "<nvcc>"
                    if value == nvcc
                    else "<cxx>"
                    if value == cxx
                    else value.replace(str(build_root), "<out>")
                    for value in command
                ],
            }
            if source in GEOMETRY_SOURCES:
                records[library]["geometry_dependencies"] = {
                    "prefix_tokens": prefix_tokens,
                    "prefix_geometry_header_sha256": sha256(GEOMETRY_HEADER),
                }
            if source == "expert_qkv.cu":
                records[library]["optimization_dependencies"] = {
                    "expert_packed_qkv": bool(expert_packed_qkv),
                    "compiler_definition": f"PI05_EXPERT_PACKED_QKV={expert_packed_qkv}",
                }
            if source == "prefix_mlp.cu":
                records[library]["optimization_dependencies"] = {
                    "prefix_mlp_lt": bool(prefix_mlp_lt),
                    "compiler_definition": f"PI05_PREFIX_MLP_LT={prefix_mlp_lt}",
                    "recipe": "SM89 first=5/20/1/0/1/0/7 down=30/17/10/1/1/0/0",
                    "recipe_target": "sm_89",
                }
        manifest = {
            "schema_version": 1,
            "scope": f"pi05-native-sm{arch}-build-provenance",
            "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "target": f"sm_{arch}",
            "precision": precision,
            "target_contract": target_contract,
            "prefix_tokens": prefix_tokens,
            "attention_backend": "fa2" if precision == "thor_fp8" else "reference",
            "expert_attention_aot": attention_aot,
            "external_headers": external_headers,
            "builder_image_id": builder_image_id,
            "compiler_versions": versions,
            "source_root": str(ROOT),
            "builder_script_sha256": sha256(Path(__file__).resolve()),
            "geometry": {
                "prefix_tokens": prefix_tokens,
                "compiler_definition": f"PI05_PREFIX_TOKENS={prefix_tokens}",
                "header": GEOMETRY_HEADER.name,
                "header_sha256": sha256(GEOMETRY_HEADER),
                "dependent_sources": sorted(GEOMETRY_SOURCES),
            },
            "optimizations": {
                "expert_packed_qkv": bool(expert_packed_qkv),
                "prefix_mlp_lt": bool(prefix_mlp_lt),
                "compiler_definition": f"PI05_EXPERT_PACKED_QKV={expert_packed_qkv}",
                "default_enabled": False,
            },
            "libraries": records,
        }
        (build_root / "build-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.rename(build_root, out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--builder-image-id")
    parser.add_argument("--prefix-tokens", type=int, choices=(968, 712, 544, 522), default=968)
    parser.add_argument("--expert-packed-qkv", type=int, choices=(0, 1), default=0)
    parser.add_argument("--prefix-mlp-lt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--cuda-target", choices=tuple(CUDA_TARGETS))
    parser.add_argument("--gpu-product", choices=tuple(HOPPER_PRODUCTS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arch", choices=("89", "90", "110"))
    parser.add_argument("--precision", choices=("bf16", "fp8", "thor_fp8"), default="bf16")
    parser.add_argument("--flashrt-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.out,
                nvcc=args.nvcc,
                cxx=args.cxx,
                builder_image_id=args.builder_image_id,
                dry_run=args.dry_run,
                arch=args.arch,
                precision=args.precision,
                prefix_tokens=args.prefix_tokens,
                flashrt_root=args.flashrt_root,
                expert_packed_qkv=args.expert_packed_qkv,
                prefix_mlp_lt=args.prefix_mlp_lt,
                cuda_target=args.cuda_target,
                gpu_product=args.gpu_product,
            ),
            indent=2,
            sort_keys=True,
        )
    )
