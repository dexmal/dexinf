"""Real production public O projection/transpose regression; no model PASS."""

import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import torch
from safetensors import safe_open
import run_public_qkv_regression as common
from dexinf.artifacts import (
    file_record,
    hash_file,
    load_bundle,
    read_json,
    utc8_now,
    write_json,
)

WRAPPER = common.WRAPPER.replace(
    '#include "dm05_cublaslt.h"',
    '#include "dm05_cublaslt.h"\n#include "dm05_public_transpose.h"',
).replace(
    "void public_qkv_destroy(void* plan)",
    r"""int public_output_run(void* plan, const void* input, const void* weight,
                      void* output, std::int64_t rows, std::int64_t bucket) {
  error.clear();
  if (!plan) { error = "null regression plan"; return 0; }
  return static_cast<dm05::PublicQkvGemm*>(plan)->RunOutputProjection(input, weight, output, rows, bucket, &error) ? 1 : 0;
}
int public_output_transpose(std::uint64_t stream, const void* input, void* output) {
  return static_cast<int>(dm05::TransposePublicOutputWeight(reinterpret_cast<cudaStream_t>(stream),
      static_cast<const std::uint16_t*>(input), static_cast<std::uint16_t*>(output)));
}
void public_qkv_destroy(void* plan)""",
)


def compile_library(source, out):
    native = source / "runtime/native/dm05"
    (out / "wrapper.cpp").write_text(WRAPPER)
    commands = [
        [
            "/usr/local/cuda/bin/nvcc",
            "-std=c++17",
            "-O3",
            "-arch=sm_89",
            "-Xcompiler=-fPIC",
            "-I" + str(native / "include"),
            "-c",
            str(native / "src/dm05_public_transpose.cu"),
            "-o",
            str(out / "transpose.o"),
        ],
        [
            "g++",
            "-shared",
            "-fPIC",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-I" + str(native / "include"),
            "-I/usr/local/cuda/include",
            *common.common_cublaslt_inputs(native)[0],
            str(out / "wrapper.cpp"),
            str(native / "src/dm05_cublaslt.cpp"),
            *common.common_cublaslt_inputs(native)[1],
            str(out / "transpose.o"),
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcublasLt",
            "-lcublas",
            "-lcudart",
            "-o",
            str(out / "production.so"),
        ],
    ]
    results = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        results.append(
            dict(
                command=command,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        )
        write_json(
            out / "compilation.json",
            dict(
                created_at_utc8=utc8_now(),
                results=results,
                sources={
                    str(p.relative_to(source)): file_record(p)
                    for p in (
                        native / "src/dm05_cublaslt.cpp",
                        native / "include/dm05_cublaslt.h",
                        *common.common_cublaslt_inputs(native)[2],
                        native / "src/dm05_public_transpose.cu",
                        native / "include/dm05_public_transpose.h",
                    )
                },
            ),
        )
        common.require(result.returncode == 0, "Production compilation failed")
    api = ctypes.CDLL(str(out / "production.so"))
    api.public_qkv_create.argtypes = [ctypes.c_uint64]
    api.public_qkv_create.restype = ctypes.c_void_p
    api.public_qkv_error.restype = ctypes.c_char_p
    api.public_qkv_destroy.argtypes = [ctypes.c_void_p]
    api.public_output_run.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2
    api.public_output_run.restype = ctypes.c_int
    api.public_output_transpose.argtypes = [
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    api.public_output_transpose.restype = ctypes.c_int
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "model", "evidence", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = load_bundle(args.bundle, require_parity=False)
    source_sha = manifest["source"]["files"]["model.safetensors"]["sha256"]
    common.require(
        hash_file(args.model / "model.safetensors") == source_sha,
        "Actual raw source identity differs",
    )
    sidecar = read_json(args.bundle / "runtime/weights.json")
    common.require(sidecar["source_model_sha256"] == source_sha, "Pack source differs")
    record = next(
        item for item in sidecar["tensors"] if item["name"] == "language.layers.0.attn.o.weight"
    )
    common.require(
        record["shape"] == [2048, 2560] and record["dtype"] == "BF16",
        "Incorrect packed weight layout",
    )
    with (args.bundle / "runtime/weights.dm05w").open("rb") as handle:
        handle.seek(record["offset"])
        raw = handle.read(record["bytes"])
    common.require(
        hashlib.sha256(raw).hexdigest() == record["sha256"],
        "Actual tensor hash differs",
    )
    packed_cpu = (
        torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(2048, 2560)
    )
    with safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as handle:
        original_cpu = handle.get_tensor(
            "model.vlm.model.language_model.layers.0.self_attn.o_proj.weight"
        ).contiguous()
    common.require(
        common.bits(packed_cpu.T.contiguous()) == common.bits(original_cpu),
        "Pack is not exact original source transpose",
    )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    api = compile_library(args.source, args.out)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    plan = None
    graphs = []
    results = []
    try:
        with torch.cuda.stream(stream):
            plan = api.public_qkv_create(stream.cuda_stream)
            common.require(bool(plan), api.public_qkv_error().decode())
            packed = packed_cpu.cuda()
            original = torch.empty((2560, 2048), device="cuda", dtype=torch.bfloat16)
            common.require(
                api.public_output_transpose(
                    stream.cuda_stream, packed.data_ptr(), original.data_ptr()
                )
                == 0,
                "Real weight transpose failed",
            )
            stream.synchronize()
            transpose = common.compare(original, original_cpu)
            patterns = (
                (torch.arange(2048 * 2560, dtype=torch.int32) % 65536)
                .to(torch.uint16)
                .view(torch.bfloat16)
                .reshape(2048, 2560)
            )
            pattern_input = patterns.cuda()
            pattern_output = torch.empty_like(original)
            common.require(
                api.public_output_transpose(
                    stream.cuda_stream,
                    pattern_input.data_ptr(),
                    pattern_output.data_ptr(),
                )
                == 0,
                "Bit-pattern transpose failed",
            )
            stream.synchronize()
            pattern_result = common.compare(pattern_output, patterns.T.contiguous())
            buffers = {
                bucket: (
                    torch.empty((bucket, 2048), device="cuda", dtype=torch.bfloat16),
                    torch.empty((bucket, 2560), device="cuda", dtype=torch.bfloat16),
                )
                for bucket in (576, 704, 768, 896, 1024)
            }
            cases = []
            for name, rows, bucket in (
                ("original880", 880, 896),
                ("full896", 896, 896),
                ("long907", 907, 1024),
            ):
                root = args.evidence / name
                input_file = root / "native-dump/prefix_layer_0_attention.bf16"
                reference_file = (
                    root / "reference/case-000/boundaries/prefix_layer_0_attention_projection.bf16"
                )
                cases.append(
                    (
                        name,
                        rows,
                        bucket,
                        common.read_bf16(input_file, (bucket, 2048)),
                        common.read_bf16(reference_file, (rows, 2560)),
                        dict(
                            input=file_record(input_file),
                            observed=file_record(reference_file),
                        ),
                    )
                )
            generator = torch.Generator(device="cpu").manual_seed(20260915)
            for rows, bucket in (
                (575, 576),
                (576, 576),
                (703, 704),
                (704, 704),
                (767, 768),
                (768, 768),
                (879, 896),
                (881, 896),
                (895, 896),
                (897, 1024),
                (908, 1024),
                (1023, 1024),
                (1024, 1024),
            ):
                cases.append(
                    (
                        f"synthetic_{rows}_{bucket}",
                        rows,
                        bucket,
                        torch.randn(bucket, 2048, generator=generator).to(torch.bfloat16),
                        None,
                        dict(cpu_seed=20260915),
                    )
                )
            for name, rows, bucket, cpu_input, observed, inputs in cases:
                x, output = buffers[bucket]
                copied = cpu_input.cuda()
                expected_valid = torch.nn.functional.linear(copied[:rows], original)
                expected = torch.zeros_like(output)
                expected[:rows].copy_(expected_valid)
                x.copy_(copied)
                output.fill_(float("nan"))

                def call():
                    status = api.public_output_run(
                        plan,
                        x.data_ptr(),
                        original.data_ptr(),
                        output.data_ptr(),
                        rows,
                        bucket,
                    )
                    common.require(status == 1, api.public_qkv_error().decode())

                call()
                stream.synchronize()
                item = dict(
                    name=name,
                    rows=rows,
                    bucket=bucket,
                    provenance=inputs,
                    direct=common.compare(output, expected),
                    tail_nonzero=int(torch.count_nonzero(output[rows:].view(torch.int16))),
                    observed=common.compare(output[:rows], observed)
                    if observed is not None
                    else None,
                    graph=[],
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    call()
                graphs.append((graph, bucket, copied, expected, item))
                results.append(item)
            # Shared input/output buffers alternate real lengths and buckets.
            for repeat in range(3):
                sequence = graphs if repeat % 2 == 0 else list(reversed(graphs))
                for graph, bucket, copied, expected, item in sequence:
                    x, output = buffers[bucket]
                    x.copy_(copied)
                    output.fill_(float("nan"))
                    graph.replay()
                    stream.synchronize()
                    item["graph"].append(common.compare(output, expected))
            x, output = buffers[896]
            invalid = []
            for label, a, w, y, rows, bucket in (
                ("null_input", 0, original.data_ptr(), output.data_ptr(), 880, 896),
                ("null_weight", x.data_ptr(), 0, output.data_ptr(), 880, 896),
                ("null_output", x.data_ptr(), original.data_ptr(), 0, 880, 896),
                (
                    "zero_rows",
                    x.data_ptr(),
                    original.data_ptr(),
                    output.data_ptr(),
                    0,
                    896,
                ),
                (
                    "rows_over_bucket",
                    x.data_ptr(),
                    original.data_ptr(),
                    output.data_ptr(),
                    897,
                    896,
                ),
                (
                    "too_large",
                    x.data_ptr(),
                    original.data_ptr(),
                    output.data_ptr(),
                    880,
                    1025,
                ),
            ):
                output.fill_(7)
                status = api.public_output_run(plan, a, w, y, rows, bucket)
                stream.synchronize()
                invalid.append(
                    dict(
                        name=label,
                        rejected=status == 0,
                        error=api.public_qkv_error().decode(),
                        untouched=bool(torch.all(output == 7)),
                    )
                )
            for graph, *_ in graphs:
                graph.reset()
            result = dict(
                schema_version=1,
                kind="public_original_layout_output_operator_regression",
                created_at_utc8=utc8_now(),
                artifact_bundle_sha256=hash_file(args.bundle / "manifest.json"),
                source_model_sha256=source_sha,
                production_library=file_record(args.out / "production.so"),
                script=file_record(__file__),
                source_weight_sha256=hashlib.sha256(common.bits(original_cpu)).hexdigest(),
                transpose=transpose,
                transpose_all_65536_bit_patterns=pattern_result,
                cases=results,
                invalid=invalid,
                runtime=dict(
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(),
                ),
                scope="Production class and CUDA transpose only; no whole-model parity/quality claim",
            )
            result["passed"] = (
                transpose["bit_mismatches"] == pattern_result["bit_mismatches"] == 0
                and all(
                    item["direct"]["bit_mismatches"] == 0
                    and item["tail_nonzero"] == 0
                    and all(g["bit_mismatches"] == 0 for g in item["graph"])
                    and (item["observed"] is None or item["observed"]["bit_mismatches"] == 0)
                    for item in results
                )
                and all(item["rejected"] and item["untouched"] for item in invalid)
            )
            write_json(args.out / "result.json", result)
            common.require(result["passed"], "Production O projection regression failed")
    finally:
        stream.synchronize()
        for graph, *_ in graphs:
            graph.reset()
        if plan:
            api.public_qkv_destroy(plan)


if __name__ == "__main__":
    main()
