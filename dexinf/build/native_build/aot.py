#!/usr/bin/env python3
"""Compile the complete fixed-shape DM05 kernel bundle for an NVIDIA GPU."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


from dexinf.build.native_build.kernel_profiles import (
    DeviceKernelProfile,
    load_device_kernel_profile,
)

# Triton's CUDA AOT loader template queries device 0 for the shared-memory
# opt-in limit, while cuModuleLoadData binds to the current context. Rebind
# only that query to the current context's device; on driver error the loader
# keeps the template's CUDA_CHECK fail-fast exit.
_LOADER_HEAD = rb"^void load_[A-Za-z0-9_]+\(\) \{\n"
_LOADER_BIN = rb"    void \*bin = \(void \*\)&CUBIN_NAME;\n"
_DEVICE_ZERO = re.compile(
    b"(" + _LOADER_HEAD + rb")    int dev = 0;\n(?=" + _LOADER_BIN + b")", re.MULTILINE
)
_CURRENT_DEVICE = b"    CUdevice dev;\n    CUDA_CHECK(cuCtxGetDevice(&dev));\n"
_BOUND_DEVICE = re.compile(_LOADER_HEAD + re.escape(_CURRENT_DEVICE) + _LOADER_BIN, re.MULTILINE)


def is_triton_loader(source: bytes) -> bool:
    return b"#define CUBIN_NAME " in source and b"\nvoid load_" in source


def bind_loader_to_current_device(source: bytes) -> bytes:
    """Return a Triton AOT loader whose attribute query uses the current context."""
    if b"int dev = 0;" not in source and len(_BOUND_DEVICE.findall(source)) == 1:
        return source
    bound, count = _DEVICE_ZERO.subn(lambda match: match.group(1) + _CURRENT_DEVICE, source)
    if count != 1 or b"int dev = 0;" in bound or len(_BOUND_DEVICE.findall(bound)) != 1:
        raise RuntimeError("unexpected Triton AOT loader template; device query not rebound")
    return bound


@dataclass(frozen=True)
class KernelSpec:
    kernel: str
    output_name: str
    signature: str
    grid: tuple[int, int, int]
    warps: int
    stages: int
    source: str = "oracle"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--profile",
        type=Path,
        default=(
            Path(__file__).resolve().parents[3]
            / "runtime/kernels/dm05/profiles/nvidia-rtx4090d.json"
        ),
        help="Validated device launch profile used for every compiled kernel.",
    )
    parser.add_argument("--buckets", type=int, nargs="+", default=[576, 704, 768, 896, 1024])
    return parser.parse_args()


def pointer_signature(count: int, dtype: str = "bf16") -> list[str]:
    return [f"*{dtype}:16"] * count


def shared_specs(profile: DeviceKernelProfile, bucket: int) -> list[KernelSpec]:
    import triton

    qknorm = profile.kernel("qkv_qknorm_rope_split", bucket)
    input_norm = profile.kernel("input_adarmsnorm", bucket)
    attn_norm = profile.kernel("suffix_attn_postnorm_residual_prenorm", bucket)
    post_ffn = profile.kernel("suffix_post_ffn_norm_residual", bucket)
    geglu = profile.kernel("geglu_gate_up", bucket)
    mlp_down = profile.kernel("mlp_down", bucket)
    specs = [
        KernelSpec(
            kernel="_bias_add_kernel",
            output_name="dm05_action_input_bias",
            signature=",".join(pointer_signature(3) + ["10", "1024", "1024"]),
            grid=(10, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_bias_silu_kernel",
            output_name="dm05_time_bias_silu",
            signature=",".join(pointer_signature(3) + ["10", "1024", "1024"]),
            grid=(10, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_elementwise_add_kernel",
            output_name="dm05_time_add",
            signature=",".join(pointer_signature(3) + ["10240", "1024"]),
            grid=(10, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_bias_add_kernel",
            output_name="dm05_modulation_bias",
            signature=",".join(pointer_signature(3) + ["10", "3072", "4096"]),
            grid=(10, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_final_adarmsnorm_kernel",
            output_name="dm05_suffix_final_adarmsnorm",
            signature=",".join(pointer_signature(3) + ["10", "1024", "1e-06", "1024"]),
            grid=(10, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_euler_bias_mask_kernel",
            output_name="dm05_action_euler_bias_mask",
            signature=",".join(pointer_signature(4) + ["10", "32", "512"]),
            grid=(1, 1, 1),
            warps=4,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_snapflow_update_kernel",
            output_name="dm05_action_snapflow_update",
            signature=",".join(pointer_signature(5) + ["10", "32", "20.0", "512"]),
            grid=(1, 1, 1),
            warps=4,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_input_adarmsnorm_kernel",
            output_name="dm05_suffix_input_adarmsnorm",
            signature=",".join(
                pointer_signature(3)
                + [
                    "3072",
                    "1",
                    "10",
                    "10",
                    "1024",
                    "1e-06",
                    str(input_norm["block_h"]),
                ]
            ),
            grid=(min(10, input_norm["max_programs"]), 1, 1),
            warps=input_norm["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_qkv_qknorm_rope_split_kernel",
            output_name="dm05_suffix_qkv_qknorm_rope",
            signature=",".join(
                pointer_signature(8)
                + [
                    "10",
                    "1",
                    "10",
                    "256",
                    "8",
                    "4",
                    "4096",
                    "1e-06",
                    str(qknorm["block_d"]),
                ]
            ),
            grid=(min(160, qknorm["max_programs"]), 1, 1),
            warps=qknorm["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_attn_postnorm_residual_prenorm_kernel",
            output_name="dm05_suffix_attn_postnorm_residual_prenorm",
            signature=",".join(
                pointer_signature(7)
                + [
                    "3072",
                    "1",
                    "3072",
                    "1",
                    "10",
                    "10",
                    "1024",
                    "1e-06",
                    "1e-06",
                    str(attn_norm["block_h"]),
                ]
            ),
            grid=(min(10, attn_norm["max_programs"]), 1, 1),
            warps=attn_norm["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_geglu_gate_up_kernel",
            output_name="dm05_suffix_geglu_gate_up",
            signature=",".join(
                pointer_signature(4)
                + [
                    "10",
                    "1024",
                    "4096",
                    str(geglu["block_m"]),
                    str(geglu["block_n"]),
                    str(geglu["block_k"]),
                ]
            ),
            grid=(
                triton.cdiv(10, geglu["block_m"]) * triton.cdiv(4096, geglu["block_n"]),
                1,
                1,
            ),
            warps=geglu["num_warps"],
            stages=geglu["num_stages"],
        ),
        KernelSpec(
            kernel="_mlp_down_kernel",
            output_name="dm05_suffix_mlp_down",
            signature=",".join(
                pointer_signature(3)
                + [
                    "10",
                    "4096",
                    "1024",
                    str(mlp_down["block_m"]),
                    str(mlp_down["block_n"]),
                    str(mlp_down["block_k"]),
                ]
            ),
            grid=(
                triton.cdiv(10, mlp_down["block_m"]) * triton.cdiv(1024, mlp_down["block_n"]),
                1,
                1,
            ),
            warps=mlp_down["num_warps"],
            stages=mlp_down["num_stages"],
        ),
        KernelSpec(
            kernel="_post_ffn_norm_residual_kernel",
            output_name="dm05_suffix_post_ffn_norm_residual",
            signature=",".join(
                pointer_signature(5)
                + [
                    "3072",
                    "1",
                    "10",
                    "10",
                    "1024",
                    "1e-06",
                    str(post_ffn["block_h"]),
                ]
            ),
            grid=(min(10, post_ffn["max_programs"]), 1, 1),
            warps=post_ffn["num_warps"],
            stages=3,
        ),
    ]
    return specs


def bucket_specs(profile: DeviceKernelProfile, bucket: int) -> list[KernelSpec]:
    import triton

    total_kv = bucket + 10
    prefix_elements = bucket * 2560
    image_merge = profile.kernel("prefix_image_merge", bucket)
    input_rmsnorm = profile.kernel("prefix_input_rmsnorm", bucket)
    qknorm = profile.kernel("qkv_qknorm_rope_split", bucket)
    attention = profile.kernel("prefix_attention", bucket)
    attn_norm = profile.kernel("prefix_attn_postnorm_residual_prenorm", bucket)
    post_ffn = profile.kernel("prefix_post_ffn_norm_residual", bucket)
    suffix_qk = profile.kernel("suffix_qk_logits", bucket)
    suffix_softmax = profile.kernel("suffix_softmax", bucket)
    suffix_value = profile.kernel("suffix_attn_value", bucket)
    specs = [
        KernelSpec(
            kernel="_embedding_lookup_kernel",
            output_name=f"dm05_prefix_embedding_b{bucket}",
            signature=",".join(
                ["*i64:16", "*bf16:16", "*bf16:16"] + [str(bucket), "262208", "2560", "1024"]
            ),
            grid=(bucket, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_prefix_image_merge_kernel",
            output_name=f"dm05_prefix_image_merge_b{bucket}",
            signature=",".join(
                ["*i64:16", "*bf16:16", "*bf16:16"]
                + [
                    "262144",
                    str(bucket),
                    "2560",
                    str(image_merge["block_scan"]),
                    str(image_merge["block_h"]),
                ]
            ),
            grid=(bucket, 1, 1),
            warps=image_merge["num_warps"],
            stages=3,
        ),
        *(
            []
            if profile.target["cuda_capability"] == [8, 9]
            else [
                KernelSpec(
                    kernel="_rmsnorm_kernel",
                    output_name=f"dm05_prefix_input_rmsnorm_b{bucket}",
                    signature=",".join(
                        pointer_signature(3)
                        + [
                            str(bucket),
                            "2560",
                            "1e-06",
                            str(input_rmsnorm["block_h"]),
                        ]
                    ),
                    grid=(min(bucket, input_rmsnorm["max_programs"]), 1, 1),
                    warps=input_rmsnorm["num_warps"],
                    stages=3,
                    source="native",
                )
            ]
        ),
        KernelSpec(
            kernel="_qkv_qknorm_rope_split_kernel",
            output_name=f"dm05_prefix_qkv_qknorm_rope_b{bucket}",
            signature=",".join(
                pointer_signature(8)
                + [
                    str(bucket),
                    "1",
                    str(bucket),
                    "256",
                    "8",
                    "4",
                    "4096",
                    "1e-06",
                    str(qknorm["block_d"]),
                ]
            ),
            grid=(min(bucket * 16, qknorm["max_programs"]), 1, 1),
            warps=qknorm["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_convert_kernel",
            output_name=f"dm05_prefix_bf16_to_fp16_b{bucket}",
            signature=",".join(["*bf16:16", "*fp16:16", str(prefix_elements), "1024"]),
            grid=((prefix_elements + 1023) // 1024, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_convert_kernel",
            output_name=f"dm05_prefix_fp16_to_bf16_b{bucket}",
            signature=",".join(["*fp16:16", "*bf16:16", str(prefix_elements), "1024"]),
            grid=((prefix_elements + 1023) // 1024, 1, 1),
            warps=8,
            stages=3,
            source="native",
        ),
        KernelSpec(
            kernel="_prefix_gqa_attention_kernel",
            output_name=f"dm05_prefix_attention_b{bucket}",
            signature=",".join(
                [
                    "*bf16:16",
                    "*bf16:16",
                    "*bf16:16",
                    "*i8:16",
                    "*i8:16",
                    "*i32:16",
                    "*i32:16",
                    "*bf16:16",
                    str(bucket),
                    "256",
                    "8",
                    "4",
                    str(attention["block_m"]),
                    str(attention["block_n"]),
                    str(attention["flex_block_m"]),
                    str(attention["flex_block_n"]),
                ]
            ),
            grid=(triton.cdiv(bucket, attention["block_m"]), 8, 1),
            warps=attention["num_warps"],
            stages=attention["num_stages"],
            source="native",
        ),
        KernelSpec(
            kernel="_prefix_attention_head_to_token_kernel",
            output_name=f"dm05_prefix_attention_head_to_token_b{bucket}",
            signature=",".join(
                [
                    "*bf16:16",
                    "*bf16:16",
                    str(bucket),
                    "256",
                    "8",
                    str(bucket * 8 * 256),
                    "1024",
                ]
            ),
            grid=((bucket * 8 * 256 + 1023) // 1024, 1, 1),
            warps=8,
            stages=1,
            source="native",
        ),
        KernelSpec(
            kernel="_prefix_attn_postnorm_residual_prenorm_kernel",
            output_name=f"dm05_prefix_attn_postnorm_residual_prenorm_b{bucket}",
            signature=",".join(
                pointer_signature(6)
                + [
                    str(bucket),
                    "2560",
                    "1e-06",
                    "1e-06",
                    str(attn_norm["block_h"]),
                ]
            ),
            grid=(min(bucket, attn_norm["max_programs"]), 1, 1),
            warps=attn_norm["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_prefix_post_ffn_norm_residual_kernel",
            output_name=f"dm05_prefix_post_ffn_norm_residual_b{bucket}",
            signature=",".join(
                pointer_signature(4)
                + [
                    str(bucket),
                    "2560",
                    "1e-06",
                    str(post_ffn["block_h"]),
                ]
            ),
            grid=(min(bucket, post_ffn["max_programs"]), 1, 1),
            warps=post_ffn["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_suffix_qk_logits_kernel",
            output_name=f"dm05_suffix_qk_logits_b{bucket}",
            signature=",".join(
                pointer_signature(3)
                + ["*i8:16", "*fp32:16"]
                + [
                    "1",
                    str(bucket),
                    "10",
                    str(total_kv),
                    str(total_kv),
                    "8",
                    "4",
                    "256",
                    "0.0625",
                    str(suffix_qk["block_m"]),
                    str(suffix_qk["block_n"]),
                    str(suffix_qk["block_d"]),
                ]
            ),
            grid=(
                8
                * triton.cdiv(10, suffix_qk["block_m"])
                * triton.cdiv(total_kv, suffix_qk["block_n"]),
                1,
                1,
            ),
            warps=suffix_qk["num_warps"],
            stages=suffix_qk["num_stages"],
        ),
        KernelSpec(
            kernel="_suffix_softmax_kernel",
            output_name=f"dm05_suffix_softmax_b{bucket}",
            signature=",".join(
                ["*fp32:16", "*bf16:16"]
                + [
                    "1",
                    "10",
                    str(total_kv),
                    str(total_kv),
                    "8",
                    str(suffix_softmax["block_m"]),
                    str(max(suffix_softmax["block_k"], triton.next_power_of_2(total_kv))),
                ]
            ),
            grid=(8 * triton.cdiv(10, suffix_softmax["block_m"]), 1, 1),
            warps=suffix_softmax["num_warps"],
            stages=3,
        ),
        KernelSpec(
            kernel="_suffix_attn_value_kernel",
            output_name=f"dm05_suffix_attn_value_b{bucket}",
            signature=",".join(
                pointer_signature(4)
                + [
                    "1",
                    str(bucket),
                    "10",
                    str(total_kv),
                    str(total_kv),
                    "8",
                    "4",
                    "256",
                    str(suffix_value["block_m"]),
                    str(suffix_value["block_n"]),
                    str(suffix_value["block_k"]),
                ]
            ),
            grid=(
                8
                * triton.cdiv(10, suffix_value["block_m"])
                * triton.cdiv(256, suffix_value["block_n"]),
                1,
                1,
            ),
            warps=suffix_value["num_warps"],
            stages=suffix_value["num_stages"],
        ),
    ]
    return [
        spec
        for spec in specs
        if bucket == 704 or spec.kernel != "_prefix_attention_head_to_token_kernel"
    ]


def validate_compile_target(cuda_capability: list[int]) -> dict:
    """Require native compilation and record Triton's effective CUDA target."""
    from triton.compiler import make_backend
    from triton.runtime import driver

    target = driver.active.get_current_target()
    expected_arch = cuda_capability[0] * 10 + cuda_capability[1]
    if target.backend != "cuda" or target.arch != expected_arch or target.warp_size != 32:
        raise ValueError(
            f"AOT target mismatch: expected cuda:{expected_arch}:32, "
            f"but Triton's active GPU target is "
            f"{target.backend}:{target.arch}:{target.warp_size}; "
            "build on a matching GPU or select a matching profile"
        )
    # TRITON_OVERRIDE_ARCH can change code generation even on a matching GPU.
    effective_arch = make_backend(target).parse_options({}).arch
    if effective_arch != f"sm{expected_arch}":
        raise ValueError(
            f"AOT target mismatch: expected sm{expected_arch}, "
            f"but Triton's effective compile architecture is {effective_arch}; "
            "remove the conflicting TRITON_OVERRIDE_ARCH override"
        )
    return asdict(target)


def compile_spec(
    spec: KernelSpec,
    destination: Path,
    compile_tool: Path,
    link_tool: Path,
    sources: dict[str, Path],
) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / spec.output_name
    subprocess.run(
        [
            sys.executable,
            str(compile_tool),
            str(sources[spec.source]),
            "--kernel-name",
            spec.kernel,
            "--signature",
            spec.signature,
            "--grid",
            ",".join(str(value) for value in spec.grid),
            "--num-warps",
            str(spec.warps),
            "--num-stages",
            str(spec.stages),
            "--out-name",
            spec.output_name,
            "--out-path",
            str(output_path),
        ],
        check=True,
    )
    headers = sorted(destination.glob(f"{spec.output_name}.*.h"))
    if len(headers) != 1:
        raise RuntimeError(f"expected one header for {spec.output_name}, got {headers}")
    loader = headers[0].with_suffix(".c")
    loader.write_bytes(bind_loader_to_current_device(loader.read_bytes()))
    linked = destination / f"{spec.output_name}_linked"
    subprocess.run(
        [sys.executable, str(link_tool), str(headers[0]), "--out", str(linked)],
        check=True,
    )
    # Triton 3.6's AOT linker embeds float constexpr spellings directly in C
    # identifiers.  Scientific notation and decimal points are invalid there.
    for generated in (linked.with_suffix(".c"), linked.with_suffix(".h")):
        source = generated.read_text(encoding="utf-8")
        source = (
            source.replace("1e-06", "1em06").replace("0.0625", "0p0625").replace("20.0", "20p0")
        )
        source = "\n".join(line.rstrip() for line in source.splitlines()).rstrip() + "\n"
        generated.write_text(source, encoding="utf-8")
    record = asdict(spec)
    record["generated_header"] = linked.with_suffix(".h").name
    record["generated_source"] = linked.with_suffix(".c").name
    return record


def main() -> None:
    import triton

    args = parse_args()
    profile = load_device_kernel_profile(args.profile)
    if sorted(set(args.buckets)) != args.buckets:
        raise ValueError("buckets must be sorted and unique")
    unsupported = sorted(set(args.buckets) - set(profile.buckets))
    if unsupported:
        raise ValueError(f"profile {profile.path} does not support buckets {unsupported}")
    compile_target = validate_compile_target(profile.target["cuda_capability"])
    triton_tools = Path(triton.__file__).resolve().parent / "tools"
    compile_tool = triton_tools / "compile.py"
    link_tool = triton_tools / "link.py"
    root = Path(__file__).resolve().parents[3]
    kernels = root / "runtime/kernels/dm05"
    sources = {
        "oracle": kernels / "dm05_triton_aot.py",
        "native": kernels / "dm05_native_kernels.py",
    }
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    manifest: dict[str, object] = {
        "version": 2,
        "target": profile.target,
        "compile_target": compile_target,
        "profile": {"path": str(profile.path), "sha256": profile.sha256},
        "shared": [],
        "buckets": {},
    }
    shared_dir = args.output_dir / "shared"
    manifest["shared"] = [
        compile_spec(spec, shared_dir, compile_tool, link_tool, sources)
        for spec in shared_specs(profile, args.buckets[0])
    ]
    bucket_records = {}
    for bucket in args.buckets:
        destination = args.output_dir / f"b{bucket}"
        bucket_records[str(bucket)] = [
            compile_spec(spec, destination, compile_tool, link_tool, sources)
            for spec in bucket_specs(profile, bucket)
        ]
    manifest["buckets"] = bucket_records
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if profile.target["cuda_capability"] == [8, 9]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dexinf.build.native_build.prefix_rmsnorm",
                "--write",
                "--bundle-dir",
                str(args.output_dir),
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            },
            check=True,
        )
    print(manifest_path)


if __name__ == "__main__":
    main()
