#!/usr/bin/env python3
"""Compile the public RoboTwin2 chunk-50 suffix; never execute inference.

Prefix bucket kernels remain shared with LIBERO. This adds only the shape-
dependent suffix launchers, preserving the chunk-10 binary assets.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
from dexinf.artifacts import hash_file
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from dexinf.build.native_build.aot import (
    KernelSpec,
    compile_spec,
    pointer_signature,
    validate_compile_target,
)


def shared_specs():
    def spec(kernel, name, pointers, constants, grid, warps=8, stages=3, source="oracle"):
        return KernelSpec(
            kernel,
            "dm05_robotwin_" + name,
            ",".join(pointer_signature(pointers) + list(map(str, constants))),
            (grid, 1, 1),
            warps,
            stages,
            source,
        )

    return [
        spec("_bias_add_kernel", "action_input_bias", 3, [50, 1024, 1024], 50, source="native"),
        spec(
            "_final_adarmsnorm_kernel",
            "suffix_final_adarmsnorm",
            3,
            [50, 1024, "1e-06", 1024],
            50,
            source="native",
        ),
        spec(
            "_euler_bias_mask_kernel",
            "action_euler_bias_mask",
            4,
            [50, 32, 2048],
            1,
            warps=4,
            source="native",
        ),
        spec(
            "_input_adarmsnorm_kernel",
            "suffix_input_adarmsnorm",
            3,
            [3072, 1, 50, 50, 1024, "1e-06", 1024],
            50,
        ),
        spec(
            "_qkv_qknorm_rope_split_kernel",
            "suffix_qkv_qknorm_rope",
            8,
            [50, 1, 50, 256, 8, 4, 4096, "1e-06", 256],
            800,
        ),
        spec(
            "_attn_postnorm_residual_prenorm_kernel",
            "suffix_attn_postnorm_residual_prenorm",
            7,
            [3072, 1, 3072, 1, 50, 50, 1024, "1e-06", "1e-06", 1024],
            50,
        ),
        spec(
            "_geglu_gate_up_kernel",
            "suffix_geglu_gate_up",
            4,
            [50, 1024, 4096, 16, 64, 32],
            256,
            warps=4,
            stages=4,
        ),
        spec(
            "_mlp_down_kernel",
            "suffix_mlp_down",
            3,
            [50, 4096, 1024, 16, 64, 64],
            64,
            warps=4,
            stages=4,
        ),
        spec(
            "_post_ffn_norm_residual_kernel",
            "suffix_post_ffn_norm_residual",
            5,
            [3072, 1, 50, 50, 1024, "1e-06", 1024],
            50,
        ),
    ]


def bucket_specs(bucket):
    total = bucket + 50
    return [
        KernelSpec(
            "_suffix_qk_logits_kernel",
            f"dm05_robotwin_suffix_qk_logits_b{bucket}",
            ",".join(
                pointer_signature(3)
                + ["*i8:16", "*fp32:16"]
                + list(map(str, [1, bucket, 50, total, total, 8, 4, 256, "0.0625", 16, 32, 64]))
            ),
            (8 * 4 * ((total + 31) // 32), 1, 1),
            4,
            4,
        ),
        KernelSpec(
            "_suffix_softmax_kernel",
            f"dm05_robotwin_suffix_softmax_b{bucket}",
            ",".join(
                ["*fp32:16", "*bf16:16"]
                + list(map(str, [1, 50, total, total, 8, 4, 1 << (total - 1).bit_length()]))
            ),
            (8 * 13, 1, 1),
            8,
            3,
        ),
        KernelSpec(
            "_suffix_attn_value_kernel",
            f"dm05_robotwin_suffix_attn_value_b{bucket}",
            ",".join(
                pointer_signature(4)
                + list(map(str, [1, bucket, 50, total, total, 8, 4, 256, 16, 64, 32]))
            ),
            (8 * 4 * 4, 1, 1),
            4,
            4,
        ),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    specs = shared_specs() + [spec for b in (896, 1024) for spec in bucket_specs(b)]
    if args.dry_run:
        print(json.dumps([asdict(spec) for spec in specs], indent=2))
        return
    import triton
    import torch

    capability = list(torch.cuda.get_device_capability())
    compile_target = validate_compile_target(capability)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("RoboTwin AOT output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    tool_dir = Path(triton.__file__).resolve().parent / "tools"
    kernel_dir = Path(__file__).resolve().parents[3] / "runtime/kernels/dm05"
    sources = {
        "oracle": kernel_dir / "dm05_triton_aot.py",
        "native": kernel_dir / "dm05_native_kernels.py",
    }
    manifest = {
        "schema_version": 1,
        "compile_target": compile_target,
        "profile": "dm05-robotwin2",
        "chunk_size": 50,
        "buckets": [896, 1024],
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "source_sha256": {name: hash_file(path) for name, path in sources.items()},
        "kernels": [],
    }
    for spec in specs:
        manifest["kernels"].append(
            compile_spec(spec, output, tool_dir / "compile.py", tool_dir / "link.py", sources)
        )
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(output / "manifest.json")


if __name__ == "__main__":
    main()
