"""Actual public suffix MLP projections, BF16 GELU and startup weight transpose.

Uses the production alias/layout: a consumed QKV-sized buffer holds gate, and
GELU overwrites up in the existing hidden buffer. M10 on Robo weights is operator
coverage, not whole-model LIBERO parity. No acceptance gate is written.
"""

import argparse
import ctypes as C
import hashlib
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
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


WRAPPER = r"""#include "dm05_cublaslt.h"
#include "dm05_public_transpose.h"
#include "dm05_prefix_mlp_bf16.h"
#include <string>
static thread_local std::string error;
extern "C" {
void* create(uint64_t stream) {
 auto p=dm05::PublicQkvGemm::Create((cudaStream_t)stream,&error); return p.release();
}
void destroy(void* p) { delete static_cast<dm05::PublicQkvGemm*>(p); }
const char* message() { return error.c_str(); }
int projection(void* p,const void* x,const void* w,void* y,int64_t m,int64_t k,int64_t n) {
 error.clear(); if(!p) return 0;
 return static_cast<dm05::PublicQkvGemm*>(p)->RunSuffixMlpProjection(x,w,y,m,k,n,&error);
}
int transpose(uint64_t stream,const void* x,void* y,size_t k,size_t n) {
 return dm05::TransposePublicLinearWeight((cudaStream_t)stream,
   static_cast<const uint16_t*>(x),static_cast<uint16_t*>(y),k,n);
}
int gelu(uint64_t stream,const void* gate,const void* up,void* y,size_t count) {
 return dm05::PrefixGeluMultiplyBf16(gate,up,y,count,(cudaStream_t)stream);
}
}
"""


def compile_library(source, out):
    native = source / "runtime/native/dm05"
    wrapper = out / "wrapper.cpp"
    wrapper.write_text(WRAPPER)
    transpose = native / "src/dm05_public_transpose.cu"
    gelu = source / "runtime/kernels/dm05/cuda/dm05_prefix_mlp_bf16.cu"
    commands = []
    for path, name, flags in [
        (transpose, "transpose", []),
        (gelu, "gelu", ["--fmad=false", "--ftz=false"]),
    ]:
        commands.append(
            [
                "/usr/local/cuda/bin/nvcc",
                "-std=c++17",
                "-O3",
                "-arch=sm_89",
                "-Xcompiler=-fPIC",
                "-I" + str(native / "include"),
                *flags,
                "-c",
                str(path),
                "-o",
                str(out / (name + ".o")),
            ]
        )
    commands.append(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-I" + str(native / "include"),
            "-I/usr/local/cuda/include",
            *common.common_cublaslt_inputs(native)[0],
            str(wrapper),
            str(native / "src/dm05_cublaslt.cpp"),
            *common.common_cublaslt_inputs(native)[1],
            str(out / "transpose.o"),
            str(out / "gelu.o"),
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcublasLt",
            "-lcublas",
            "-lcudart",
            "-o",
            str(out / "production.so"),
        ]
    )
    records = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        records.append(
            {
                "command": command,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
        write_json(
            out / "compilation.json",
            {
                "created_at_utc8": utc8_now(),
                "commands": records,
                "sources": {
                    str(p.relative_to(source)): file_record(p)
                    for p in [
                        transpose,
                        gelu,
                        native / "src/dm05_cublaslt.cpp",
                        native / "include/dm05_cublaslt.h",
                        *common.common_cublaslt_inputs(native)[2],
                        native / "include/dm05_public_transpose.h",
                    ]
                },
            },
        )
        common.require(result.returncode == 0, "Production compilation failed")
    lib = C.CDLL(str(out / "production.so"))
    lib.create.argtypes, lib.create.restype = [C.c_uint64], C.c_void_p
    lib.destroy.argtypes = [C.c_void_p]
    lib.message.restype = C.c_char_p
    lib.projection.argtypes, lib.projection.restype = (
        [C.c_void_p] * 4 + [C.c_int64] * 3,
        C.c_int,
    )
    lib.transpose.argtypes, lib.transpose.restype = (
        [C.c_uint64, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t],
        C.c_int,
    )
    lib.gelu.argtypes, lib.gelu.restype = (
        [C.c_uint64] + [C.c_void_p] * 3 + [C.c_size_t],
        C.c_int,
    )
    return lib


def exact(a, b):
    result = common.compare(a, b)
    common.require(result["bit_mismatches"] == 0, result)
    return result


def observed(evidence, name, bundle_sha):
    root = evidence / name / "reference"
    reference = read_json(root / "reference.json")
    common.require(reference["bundle_sha256"] == bundle_sha, "Observed bundle differs")
    path = root / "case-000/boundaries/boundaries.json"
    common.require(
        file_record(path)
        == {k: reference["cases"][0]["layer_boundaries"][k] for k in ("sha256", "size_bytes")},
        "Boundary manifest changed",
    )
    metadata = read_json(path)
    tensors = []
    records = {}
    for key, width in [
        ("suffix_layer_0_mlp_input", 1024),
        ("suffix_layer_0_mlp_hidden", 4096),
        ("suffix_layer_0_mlp_output", 1024),
    ]:
        record = metadata["tensors"][key]
        common.require(
            record["shape"] == [1, 50, width] and record["dtype"] == "torch.bfloat16",
            "Boundary shape/dtype differs",
        )
        tensor_path = path.parent / record["file"]
        common.require(
            file_record(tensor_path) == {k: record[k] for k in ("sha256", "size_bytes")},
            "Observed tensor changed",
        )
        tensors.append(common.read_bf16(tensor_path, (50, width)))
        records[key] = record
    return tensors, {
        "reference": file_record(root / "reference.json"),
        "boundaries": file_record(path),
        "tensors": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "model", "evidence", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    common.require(torch.cuda.device_count() == 1, "Expose exactly one GPU")
    manifest = load_bundle(args.bundle, require_parity=False)
    bundle_sha = hash_file(args.bundle / "manifest.json")
    model_sha = manifest["source"]["files"]["model.safetensors"]["sha256"]
    common.require(
        hash_file(args.model / "model.safetensors") == model_sha,
        "Source weights differ",
    )
    side = read_json(args.bundle / "runtime/weights.json")
    common.require(side["source_model_sha256"] == model_sha, "Pack source differs")
    records = {v["name"]: v for v in side["tensors"]}
    api = compile_library(args.source, args.out)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    generator = torch.Generator(device="cpu").manual_seed(20260916)
    weights = []
    weight_proof = []
    cases = []
    graphs = []
    guards = []
    plan = None
    try:
        with torch.no_grad(), torch.cuda.stream(stream):
            plan = api.create(stream.cuda_stream)
            common.require(bool(plan), api.message().decode())
            with (
                safe_open(
                    str(args.model / "model.safetensors"), framework="pt", device="cpu"
                ) as model,
                (args.bundle / "runtime/weights.dm05w").open("rb") as pack,
            ):
                for layer in range(34):
                    triplet = []
                    for role in ("gate", "up", "down"):
                        k, n = (4096, 1024) if role == "down" else (1024, 4096)
                        record = records[f"action.layers.{layer}.mlp.{role}.weight"]
                        key = f"model.action_expert.layers.{layer}.mlp.{role}_proj.weight"
                        common.require(
                            record["shape"] == [k, n]
                            and record["dtype"] == "BF16"
                            and record["sources"] == [key]
                            and record["bytes"] == k * n * 2,
                            "Packed MLP contract differs",
                        )
                        original = model.get_tensor(key).contiguous()
                        common.require(
                            original.dtype == torch.bfloat16 and tuple(original.shape) == (n, k),
                            "Source MLP contract differs",
                        )
                        pack.seek(record["offset"])
                        payload = pack.read(record["bytes"])
                        common.require(
                            hashlib.sha256(payload).hexdigest() == record["sha256"]
                            and payload == common.bits(original.T.contiguous()),
                            "Source/pack transpose differs",
                        )
                        packed = original.T.contiguous().cuda()
                        restored = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
                        common.require(
                            api.transpose(
                                stream.cuda_stream,
                                packed.data_ptr(),
                                restored.data_ptr(),
                                k,
                                n,
                            )
                            == 0,
                            "Transpose failed",
                        )
                        weight_proof.append(
                            {
                                "layer": layer,
                                "role": role,
                                "record": record,
                                "transpose": exact(restored, original),
                            }
                        )
                        triplet.append(restored)
                        del packed
                    weights.append(triplet)
            cache_bytes = sum(t.numel() * t.element_size() for triplet in weights for t in triplet)
            common.require(cache_bytes == 816 * (1 << 20), "Unexpected original weight cache")
            buffers = {}
            for rows in (10, 37, 50):
                sizes = [rows * 1024, rows * 4096, rows * 4096, rows * 1024]
                stores = [
                    torch.full((n + 512,), 13, device="cuda", dtype=torch.bfloat16) for n in sizes
                ]
                views = [store[256:-256].view(rows, -1) for store in stores]
                # Diagnostic snapshots preserve up before the production in-place GELU.
                snapshots = [torch.empty_like(views[1]) for _ in range(3)]
                buffers[rows] = (stores, views, snapshots)

            def boundary_guards(rows):
                return all(
                    bool(torch.all(v[:256] == 13) and torch.all(v[-256:] == 13))
                    for v in buffers[rows][0]
                )

            def projection(x, w, y, rows, k, n):
                common.require(
                    api.projection(plan, x.data_ptr(), w.data_ptr(), y.data_ptr(), rows, k, n) == 1,
                    api.message().decode(),
                )

            def enqueue(rows, layer):
                _, (x, gate, hidden, y), (gate_copy, up_copy, hidden_copy) = buffers[rows]
                wg, wu, wd = weights[layer]
                projection(x, wg, gate, rows, 1024, 4096)
                projection(x, wu, hidden, rows, 1024, 4096)
                gate_copy.copy_(gate)
                up_copy.copy_(hidden)
                common.require(
                    api.gelu(
                        stream.cuda_stream,
                        gate.data_ptr(),
                        hidden.data_ptr(),
                        hidden.data_ptr(),
                        rows * 4096,
                    )
                    == 0,
                    "GELU failed",
                )
                hidden_copy.copy_(hidden)
                projection(hidden, wd, y, rows, 4096, 1024)

            def oracle(rows, layer):
                x = buffers[rows][1][0]
                wg, wu, wd = weights[layer]
                gate = F.linear(x, wg)
                up = F.linear(x, wu)
                hidden = F.gelu(gate, approximate="tanh") * up
                return gate, up, hidden, F.linear(hidden, wd)

            def comparisons(rows, expected):
                _, views, snapshots = buffers[rows]
                actual = [*snapshots, views[3]]
                common.require(boundary_guards(rows), "Output extent guard changed")
                return {
                    name: exact(a, b)
                    for name, a, b in zip(("gate", "up", "hidden", "down"), actual, expected)
                }

            def random_input(rows):
                return torch.randn(
                    (rows, 1024), generator=generator, dtype=torch.float32
                ).bfloat16()

            for name in ("original880", "full896", "long907"):
                (cpu, observed_hidden, observed_down), identity = observed(
                    args.evidence, name, bundle_sha
                )
                buffers[50][1][0].copy_(cpu)
                expected = oracle(50, 0)
                observer = {
                    "hidden": exact(expected[2], observed_hidden),
                    "down": exact(expected[3], observed_down),
                }
                enqueue(50, 0)
                direct = comparisons(50, expected)
                graph = torch.cuda.CUDAGraph()
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    enqueue(50, 0)
                replays = []
                for repeat in range(3):
                    if repeat == 2:
                        buffers[50][1][0].copy_(cpu * 0.5)
                    target = oracle(50, 0)
                    for value in buffers[50][1][1:]:
                        value.fill_(7)
                    graph.replay()
                    replays.append(comparisons(50, target))
                stream.synchronize()
                graph.reset()
                cases.append(
                    {
                        "name": name,
                        "identity": identity,
                        "observer": observer,
                        "direct": direct,
                        "graph": replays,
                    }
                )
                print(name, "four boundaries + graph exact", flush=True)
            for layer in range(34):
                for rows in (10, 37, 50):
                    buffers[rows][1][0].copy_(random_input(rows))
                    target = oracle(rows, layer)
                    enqueue(rows, layer)
                    item = {
                        "name": f"layer{layer}-M{rows}",
                        "direct": comparisons(rows, target),
                        "graph": [],
                    }
                    graph = torch.cuda.CUDAGraph()
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        enqueue(rows, layer)
                    cases.append(item)
                    graphs.append((graph, rows, layer, item))
            for repeat in range(3):
                for graph, rows, layer, item in reversed(graphs) if repeat == 1 else graphs:
                    buffers[rows][1][0].copy_(random_input(rows))
                    target = oracle(rows, layer)
                    for value in buffers[rows][1][1:]:
                        value.fill_(7)
                    graph.replay()
                    item["graph"].append(comparisons(rows, target))
                print("all34 M10/50 graphs exact round", repeat, flush=True)
            for k, n, role in [(1024, 4096, 0), (4096, 1024, 2)]:
                stores, views, _ = buffers[50]
                x = views[0] if k == 1024 else views[2]
                y = views[1] if n == 4096 else views[3]
                weight = weights[0][role]
                a, b, c = x.data_ptr(), weight.data_ptr(), y.data_ptr()
                specs = [
                    ("null-x", 0, b, c, 50, k, n),
                    ("null-w", a, 0, c, 50, k, n),
                    ("null-y", a, b, 0, 50, k, n),
                ]
                specs += [(f"rows-{m}", a, b, c, m, k, n) for m in (-1, 0, 9, 11, 49, 51, 1024)]
                specs += [
                    (f"shape-{kk}-{nn}", a, b, c, 50, kk, nn)
                    for kk, nn in [
                        (1024, 1024),
                        (4096, 4096),
                        (0, n),
                        (k, 0),
                        (-1, n),
                        (k, 5120),
                    ]
                ]
                specs += [
                    ("alias-x", a, b, a, 50, k, n),
                    ("alias-w", a, b, b, 50, k, n),
                    ("partial-x", a, b, a + 2, 50, k, n),
                    ("partial-w", a, b, b + 2, 50, k, n),
                    ("inputs-alias", b, b, c, 50, k, n),
                    ("odd-x", a + 1, b, c, 50, k, n),
                    ("odd-w", a, b + 1, c, 50, k, n),
                    ("odd-y", a, b, c + 1, 50, k, n),
                    ("wrap-x", 2 ** (C.sizeof(C.c_void_p) * 8) - 2, b, c, 50, k, n),
                ]
                for label, aa, bb, cc, m, kk, nn in specs:
                    before = tuple(common.bits(t) for t in [*stores, weight])
                    status = api.projection(plan, aa, bb, cc, m, kk, nn)
                    stream.synchronize()
                    unchanged = before == tuple(common.bits(t) for t in [*stores, weight])
                    common.require(status == 0 and unchanged, label)
                    guards.append(
                        {
                            "shape": [k, n],
                            "name": label,
                            "rejected": True,
                            "all_actual_buffers_unchanged": True,
                        }
                    )
            stream.synchronize()
            free, total = torch.cuda.mem_get_info()
            result = {
                "schema_version": 1,
                "created_at_utc8": utc8_now(),
                "status": "passed",
                "scope": "same-input operator only; not full model/FP8/LIBERO parity",
                "bundle_sha256": bundle_sha,
                "source_weights_sha256": model_sha,
                "test_script": file_record(Path(__file__)),
                "weight_transpose": weight_proof,
                "retained_original_weight_bytes": cache_bytes,
                "device_memory_after_all_graphs": {
                    "free_bytes": free,
                    "total_bytes": total,
                },
                "cases": cases,
                "invalid_arguments": guards,
                "production_layout": "gate reuses consumed QKV buffer; GELU overwrites up into hidden; separate down output; all graphs share one cuBLAS handle/workspace and per-M buffers",
            }
            write_json(args.out / "result.json", result)
            print("PASS", len(cases), "cases", len(guards), "invalids", flush=True)
    finally:
        stream.synchronize()
        for graph, _, _, _ in graphs:
            graph.reset()
        if plan:
            api.destroy(plan)


if __name__ == "__main__":
    main()
