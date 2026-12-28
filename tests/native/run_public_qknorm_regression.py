#!/usr/bin/env python3
"""Compile/run actual public CUDA QKNorm/RoPE against the loaded Torch oracle.

Uses the recorded real QKV and all supported prefix lengths with independent
random inputs. Does not invoke a model, server or production graph benchmark.
"""

import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dexinf.artifacts import file_record, read_json, utc8_now, write_json  # noqa: E402
from tools.scripts.compare_snapflow_reference import error_stats, read_bf16  # noqa: E402


WRAPPER = r"""
#include "dm05_public_qknorm.h"
#include <cstring>
extern "C" int launch(void* qkv,void* qw,void* kw,void* cos,void* sin,
    void* q,void* k,void* v,unsigned long n,void* stream) {
  return dm05::PublicPrefixQkNormRope(qkv,qw,kw,cos,sin,q,k,v,n,(cudaStream_t)stream);
}
extern "C" int rope(void* inv,void* cos,void* sin,unsigned long n,void* stream) {
  return dm05::PublicRopeTable(inv,cos,sin,n,(cudaStream_t)stream);
}
extern "C" void inverse(float theta,float factor,float* output) {
  const auto values=dm05::PublicRopeInverseFrequency(theta,factor);
  std::memcpy(output,values.data(),sizeof(values));
}
"""


def run(args):
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers.models.gemma3.modeling_gemma3 import (
        Gemma3RMSNorm,
        Gemma3RotaryEmbedding,
        Gemma3TextConfig,
        apply_rotary_pos_emb,
    )

    args.out.mkdir(parents=True, exist_ok=False)
    source = args.source / "runtime/native/dm05"
    (args.out / "wrapper.cu").write_text(WRAPPER)
    command = [
        "/usr/local/cuda/bin/nvcc",
        "-std=c++17",
        "-O3",
        "--fmad=false",
        "-arch=sm_89",
        "-shared",
        "-Xcompiler=-fPIC",
        "-I" + str(source / "include"),
        str(source / "src/dm05_public_qknorm.cu"),
        str(args.out / "wrapper.cu"),
        "-o",
        str(args.out / "kernel.so"),
    ]
    subprocess.run(command, check=True)
    library = ctypes.CDLL(str(args.out / "kernel.so"))
    library.launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_size_t, ctypes.c_void_p]
    library.launch.restype = ctypes.c_int
    library.rope.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t, ctypes.c_void_p]
    library.rope.restype = ctypes.c_int
    library.inverse.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
    library.inverse.restype = None
    if torch.cuda.device_count() != 1:
        raise ValueError("Regression expects exactly one explicitly assigned GPU")
    torch.cuda.init()
    stream = torch.cuda.current_stream().cuda_stream
    config = read_json(args.model / "config.json")["vlm_config"]["text_config"]
    rope_module = Gemma3RotaryEmbedding(Gemma3TextConfig(**config)).cuda()
    weights, weight_records = [], {}
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as tensors:
        for letter in "qk":
            weight = tensors.get_tensor(
                f"model.vlm.model.language_model.layers.0.self_attn.{letter}_norm.weight"
            ).cuda()
            if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (256,):
                raise ValueError("Unexpected source norm weight")
            weight_records[letter] = hashlib.sha256(
                weight.cpu().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            weights.append(weight)

    def check(status):
        if status:
            raise RuntimeError(f"Native CUDA error {status}")

    def stats(a, b):
        a, b = a.cpu().contiguous(), b.cpu().contiguous()
        return {
            **error_stats(a.float().numpy(), b.float().numpy()),
            "bf16_bit_mismatches": int(
                torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))
            ),
        }

    table_results, tables, hf_tables = {}, {}, {}
    with torch.inference_mode():
        for kind, theta, factor in (
            ("sliding_attention", 10000.0, 1.0),
            ("full_attention", 1000000.0, 8.0),
        ):
            inverse = np.empty(128, dtype=np.float32)
            library.inverse(theta, factor, inverse.ctypes.data)
            inverse_tensor = torch.from_numpy(inverse).cuda()
            actual = [
                torch.empty((1, 1074, 256), dtype=torch.bfloat16, device="cuda") for _ in range(2)
            ]
            check(
                library.rope(
                    inverse_tensor.data_ptr(),
                    actual[0].data_ptr(),
                    actual[1].data_ptr(),
                    1074,
                    stream,
                )
            )
            expected = rope_module(
                actual[0], torch.arange(1074, device="cuda")[None], layer_type=kind
            )
            table_results[kind] = {
                key: stats(a, b) for key, a, b in zip(("cos", "sin"), actual, expected)
            }
            tables[kind], hf_tables[kind] = actual, expected

        results = {}

        def execute(label, qkv, length, expected_from_record=None):
            for kind in tables:
                cos, sin = [t[:, :length].contiguous() for t in tables[kind]]
                output = [
                    torch.empty((1, heads, length, 256), device="cuda", dtype=torch.bfloat16)
                    for heads in (8, 4, 4)
                ]

                def launch():
                    check(
                        library.launch(
                            *(t.data_ptr() for t in (qkv, *weights, cos, sin, *output)),
                            length,
                            torch.cuda.current_stream().cuda_stream,
                        )
                    )

                launch()
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    launch()
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                normed = []
                for begin, heads, weight in ((0, 8, weights[0]), (2048, 4, weights[1])):
                    raw = (
                        qkv[:, begin : begin + heads * 256]
                        .contiguous()
                        .reshape(1, length, heads, 256)
                    )
                    norm = Gemma3RMSNorm(256, eps=1e-6).cuda().to(torch.bfloat16)
                    norm.weight.copy_(weight)
                    normed.append(norm(raw).transpose(1, 2))
                expected_qk = apply_rotary_pos_emb(
                    *normed, *(t[:, :length].contiguous() for t in hf_tables[kind])
                )
                expected_v = qkv[:, 3072:].reshape(1, length, 4, 256).transpose(1, 2)
                values = {
                    name: stats(a, b)
                    for name, a, b in zip(
                        ("query", "key", "value"), output, (*expected_qk, expected_v)
                    )
                }
                if expected_from_record is not None and kind == "sliding_attention":
                    values["vs_observed_reference"] = {
                        name: stats(a[:, :, :880], b)
                        for name, a, b in zip(
                            ("query", "key", "value"), output, expected_from_record
                        )
                    }
                results[label + "/" + kind] = values

        case = args.reference / "case-000"
        bits, _ = read_bf16(args.native_dump / "prefix_layer_0_qkv.bf16", (896, 4096))
        actual_qkv = torch.from_numpy(bits.copy()).view(torch.bfloat16).cuda()
        records = read_json(case / "boundaries/boundaries.json")["tensors"]
        qkv_record = records["prefix_layer_0_qkv"]
        reference_bits, _ = read_bf16(case / "boundaries" / qkv_record["file"], qkv_record["shape"])
        if not np.array_equal(bits[:880], reference_bits[0]):
            raise ValueError("The actual native/reference QKV inputs differ")
        observed = []
        for name in ("query", "key", "value"):
            record = records["prefix_layer_0_" + name]
            path = case / "boundaries" / record["file"]
            if file_record(path)["sha256"] != record["sha256"]:
                raise ValueError("Observed tensor hash mismatch")
            bits, _ = read_bf16(path, record["shape"])
            observed.append(torch.from_numpy(bits.copy()).view(torch.bfloat16).cuda())
        execute("actual_native_qkv_b896", actual_qkv, 896, observed)
        generator = torch.Generator(device="cpu").manual_seed(20260915)
        for length in (576, 704, 768, 896, 1024):
            qkv = (torch.randn((length, 4096), generator=generator) * 7).to(torch.bfloat16).cuda()
            execute(f"independent_random_b{length}", qkv, length)

    def failures(value):
        if isinstance(value, dict):
            return value.get("bf16_bit_mismatches", 0) + sum(
                failures(v) for v in value.values() if isinstance(v, dict)
            )
        return 0

    result = {
        "schema_version": 1,
        "kind": "public_prefix_qknorm_native_gpu_regression",
        "created_at_utc8": utc8_now(),
        "status": "passed" if failures(results) + failures(table_results) == 0 else "failed",
        "tables": table_results,
        "cases": results,
        "graph_replays_per_case": 3,
        "source": {
            "cuda": file_record(source / "src/dm05_public_qknorm.cu"),
            "header": file_record(source / "include/dm05_public_qknorm.h"),
            "wrapper": file_record(args.out / "wrapper.cu"),
            "script": file_record(Path(__file__)),
        },
        "compile_command": command,
        "library": file_record(args.out / "kernel.so"),
        "reference": file_record(args.reference / "reference.json"),
        "inputs": {
            "native_qkv": file_record(args.native_dump / "prefix_layer_0_qkv.bf16"),
            "boundaries": file_record(case / "boundaries/boundaries.json"),
            "model_config": file_record(args.model / "config.json"),
            "norm_weight_bf16_sha256": weight_records,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
        "scope": "Only public prefix QK norm/rotation and startup tables; no full-model or legacy-runtime parity claim",
    }
    write_json(args.out / "result.json", result)
    print(result["status"], "tables", table_results, flush=True)
    for name, item in results.items():
        print(
            name,
            {k: v.get("bf16_bit_mismatches", "nested") for k, v in item.items()},
            flush=True,
        )
    if result["status"] != "passed":
        raise ValueError("Actual native public QKNorm/RoPE regression failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "reference", "native-dump", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
