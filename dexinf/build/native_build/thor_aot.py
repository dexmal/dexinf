#!/usr/bin/env python3
"""Build the fixed thorFP8 launch table. Python/Triton are build dependencies only."""

import argparse
import json
from pathlib import Path

import triton

from dexinf.build.native_build.aot import KernelSpec, compile_spec, validate_compile_target

BUCKETS = (576, 704, 768, 896, 1024)


def matching_baseline(spec, records):
    """Reuse only shared, ABI-identical attention kernels with identical tuning."""
    if spec.kernel not in ("_suffix_qk_logits_kernel", "_suffix_softmax_kernel"):
        return None
    for record in records:
        if record["kernel"] != spec.kernel:
            continue
        if (
            record["signature"] == spec.signature
            and tuple(record["grid"]) == spec.grid
            and record["warps"] == spec.warps
            and record["stages"] == spec.stages
        ):
            return record
    return None


def specs(bucket, suffix_length):
    if type(suffix_length) is not int or suffix_length <= 0:
        raise ValueError("suffix_length must be a positive integer")
    result = []

    def add(name, kernel, types, constants, grid, warps=8, stages=3):
        result.append(
            (
                name,
                len(types),
                KernelSpec(
                    kernel,
                    f"thor_{name}_b{bucket}_n{suffix_length}",
                    ",".join([f"*{t}:16" for t in types] + [str(x) for x in constants]),
                    (grid, 1, 1),
                    warps,
                    stages,
                    "thor",
                ),
            )
        )

    for label, width, dtype in (("input", 2560, "bf16"), ("attn", 2048, "fp16")):
        elements = bucket * width
        parts = triton.cdiv(elements, 4096)
        add(
            f"{label}_amax",
            "_prefix_projection_amax_partial_kernel",
            [dtype, "fp32"],
            [elements, 4096],
            parts,
            4,
        )
        add(
            f"{label}_scale",
            "_prefix_projection_finish_scale_kernel",
            ["fp32", "fp32"],
            [parts, 448, triton.next_power_of_2(parts)],
            1,
            4,
        )
        add(
            f"{label}_pack",
            "_prefix_projection_pack_fp8_kernel",
            [dtype, "fp8e4nv", "fp32"],
            [elements, 4096],
            parts,
            4,
        )
    add(
        "prefix_norm_pack",
        "attn_norm_pack_kernel",
        ["fp16", "bf16", "bf16", "bf16", "bf16", "u8", "fp8e4nv", "fp32"],
        ["1e-06", "1e-06"],
        bucket,
    )
    m, n, warps = (8, 256, 4) if bucket == 768 else (2, 512, 2)
    add(
        "prefix_geglu",
        "_prefix_geglu_quantize_fp4_kernel",
        ["bf16", "bf16", "u8", "fp8e4nv", "fp32"],
        [bucket, 10240, m, n],
        triton.cdiv(bucket, m) * triton.cdiv(10240, n),
        warps,
        4,
    )
    add("prefix_post", "post_ffn_norm_kernel", ["bf16"] * 4, ["1e-06"], bucket)
    add(
        "prefix_image_attention",
        "_prefix_image_attention_kernel",
        ["fp16"] * 3 + ["i64"] * 3 + ["fp16"],
        [bucket, 64, 64],
        8 * triton.cdiv(bucket, 64),
        4,
        2,
    )
    add(
        "suffix_input",
        "_input_adarmsnorm_quantize_kernel",
        ["bf16", "bf16", "i8", "fp32"],
        [3072, 1, 16, suffix_length, suffix_length, 1024, "1e-06", 1024],
        suffix_length,
    )
    add(
        "suffix_norm",
        "_attn_postnorm_residual_prenorm_quantize_kernel",
        ["bf16"] * 6 + ["i8", "fp32"],
        [3072, 1, 3072, 1, 16, suffix_length, suffix_length, 1024, "1e-06", "1e-06", 1024],
        suffix_length,
    )
    add(
        "suffix_post_next",
        "_post_ffn_norm_residual_prenorm_quantize_kernel",
        ["bf16"] * 6 + ["i8", "fp32"],
        [3072, 1, 3072, 1, 16, suffix_length, suffix_length, 1024, "1e-06", "1e-06", 1024],
        suffix_length,
    )
    # Preserve DM05's FP32 logits -> BF16 probabilities -> INT8 output boundary.
    # D256 wins only at the two endpoint buckets; AV128 wins across all five.
    qn = 32 if bucket == 576 else 64
    qd = 256 if bucket in (576, 1024) else 64
    stages = 4 if bucket in (576, 1024) else 2
    sm = 1 if bucket in (704, 768) else 4
    total = bucket + suffix_length
    add(
        "suffix_qk",
        "_suffix_qk_logits_kernel",
        ["bf16"] * 3 + ["i8", "fp32"],
        [1, bucket, suffix_length, total, total, 8, 4, 256, "0.0625", 16, qn, qd],
        8 * triton.cdiv(suffix_length, 16) * triton.cdiv(total, qn),
        4,
        stages,
    )
    add(
        "suffix_softmax",
        "_suffix_softmax_kernel",
        ["fp32", "bf16"],
        [1, suffix_length, total, total, 8, sm, max(1024, triton.next_power_of_2(total))],
        8 * triton.cdiv(suffix_length, sm),
    )
    add(
        "suffix_value",
        "_suffix_attn_value_kernel",
        ["bf16"] * 3 + ["i8", "fp32"],
        [1, bucket, suffix_length, total, total, 8, 4, 256, 16, 64, 128, 1],
        8 * triton.cdiv(suffix_length, 16) * 4,
        4,
        2 if bucket <= 704 else 4,
    )
    return result


def build_kernel_table(baseline, compile_kernel, buckets, suffix_length, reuse=None):
    """Compile each distinct specialization once, keeping per-bucket dispatch."""
    table, compiled = {}, {}
    for bucket in buckets:
        records = []
        for name, _, spec in specs(bucket, suffix_length):
            existing = matching_baseline(spec, baseline["buckets"][str(bucket)])
            key = (
                spec.source,
                spec.kernel,
                spec.signature,
                spec.grid,
                spec.warps,
                spec.stages,
            )
            reused_prefix = (
                next((r for r in (reuse or {}).get(bucket, []) if r["field"] == name), None)
                if name.startswith("prefix_")
                or name.startswith("input_")
                or name.startswith("attn_")
                else None
            )
            if reused_prefix is not None:
                record = reused_prefix
            elif existing is not None:
                record = {**existing, "reused_from_baseline": True}
            elif key in compiled:
                record = {
                    **compiled[key],
                    "reused_specialization": compiled[key]["output_name"],
                }
            else:
                record = compile_kernel(spec)
                compiled[key] = record
            records.append({**record, "field": name})
        table[bucket] = records
    return table, list(compiled.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        required=True,
        help="SM110 baseline AOT bundle to link shared, identically tuned kernels from",
    )
    args = parser.parse_args()
    baseline = json.loads((args.baseline_dir / "manifest.json").read_text())
    if baseline["target"]["cuda_capability"] != [11, 0]:
        raise ValueError("thorFP8 requires an SM110 baseline AOT bundle")
    expected_target = {"backend": "cuda", "arch": 110, "warp_size": 32}
    if baseline.get("compile_target") != expected_target:
        raise ValueError(
            "thorFP8 requires a baseline with a verified SM110 compile_target; "
            "rebuild it with python -m dexinf.build.native_build.aot on an SM110 GPU"
        )
    compile_target = validate_compile_target([11, 0])
    if args.output_dir.exists():
        raise ValueError("output directory already exists; choose a fresh build directory")
    args.output_dir.mkdir(parents=True)
    root = Path(__file__).resolve().parents[3]
    compiler = Path(triton.__file__).parent / "tools"
    sources = {"thor": root / "runtime/kernels/dm05/dm05_thor_kernels.py"}

    def compile_kernel(spec):
        return compile_spec(
            spec,
            args.output_dir,
            compiler / "compile.py",
            compiler / "link.py",
            sources,
        )

    norm_record = compile_kernel(
        KernelSpec(
            "_thor_gemma_rmsnorm",
            "thor_liger_norm_b896",
            "*bf16:16,*bf16:16,*bf16:16,*fp32:16",
            (896, 1, 1),
            8,
            3,
            "thor",
        ),
    )
    profile_tables = []
    table, compiled = build_kernel_table(baseline, compile_kernel, BUCKETS, 10)
    profile_tables.append((10, table))
    extended_table, extended_compiled = build_kernel_table(
        baseline, compile_kernel, (896, 1024), 50, table
    )
    profile_tables.append((50, extended_table))
    owned_records = [norm_record, *compiled, *extended_compiled]
    headers = sorted(
        {f'#include "{norm_record["generated_header"]}"'}
        | {
            f'#include "{record["generated_header"]}"'
            for _, profile in profile_tables
            for records in profile.values()
            for record in records
        }
    )
    fields = specs(BUCKETS[0], profile_tables[0][0])
    header = [
        "#pragma once",
        "#include <cuda.h>",
        "#include <cstddef>",
        "namespace dm05 {",
        "struct ThorKernels {",
    ]
    for name, count, _ in fields:
        header.append(
            f"  CUresult (*{name})(CUstream, " + ", ".join(["CUdeviceptr"] * count) + ");"
        )
    header += [
        "};",
        "const ThorKernels& GetThorKernels(std::size_t bucket, std::size_t suffix_length);",
        "void LoadThorKernels();",
        "void UnloadThorKernels();",
        "CUresult ThorLigerNorm896(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr);",
        "}",
    ]
    (args.output_dir / "dm05_thor_aot.h").write_text("\n".join(header) + "\n")
    source = [
        '#include "dm05_thor_aot.h"',
        "#include <stdexcept>",
        'extern "C" {',
        *headers,
        "}",
        "namespace dm05 {",
        "CUresult ThorLigerNorm896(CUstream s, CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, CUdeviceptr r) {",
        "return thor_liger_norm_b896_default(s, x, w, y, r); }",
    ]
    source += [
        "struct ThorKernelProfile {",
        "  std::size_t bucket;",
        "  std::size_t suffix_length;",
        "  ThorKernels kernels;",
        "};",
        "static const ThorKernelProfile profiles[] = {",
    ]
    for suffix_length, profile in profile_tables:
        for bucket, records in profile.items():
            source += [
                f"{{{bucket}, {suffix_length}, {{",
                *[f"  {record['output_name']}_default," for record in records],
                "}},",
            ]
    source += [
        "};",
        "const ThorKernels& GetThorKernels(std::size_t b, std::size_t n) {",
        "  for (const auto& profile : profiles)",
        "    if (profile.bucket == b && profile.suffix_length == n)",
        "      return profile.kernels;",
        '  throw std::invalid_argument("no compiled Thor kernel profile");',
        "}",
    ]
    for verb, function in (("load", "Load"), ("unload", "Unload")):
        source += [
            f"void {function}ThorKernels() {{",
            *[f"{verb}_{record['output_name']}();" for record in owned_records],
            "}",
        ]
    source += ["}"]
    (args.output_dir / "dm05_thor_aot.cpp").write_text("\n".join(source) + "\n")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "aot_profile_id": "nvidia-thor-dm05-aot-v1",
                "capability": [11, 0],
                "compile_target": compile_target,
                "compiled_specializations": len(owned_records),
                "suffix_profiles": {
                    str(suffix_length): profile for suffix_length, profile in profile_tables
                },
                "liger_norm_896": norm_record,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
