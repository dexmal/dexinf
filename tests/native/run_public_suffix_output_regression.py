"""Production suffix O/transpose GPU regression; never grants model parity.

Compile the real C++ class and CUDA transpose, verify all 34 packed weights
against safetensors, then compare original-layout GEMM with public Torch Linear.
M=10 is operator shape coverage on RoboTwin2 weights, not a LIBERO model test.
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

WRAPPER = common.WRAPPER.replace(
    '#include "dm05_cublaslt.h"',
    '#include "dm05_cublaslt.h"\n#include "dm05_public_transpose.h"',
).replace(
    "void public_qkv_destroy(void* plan)",
    r"""int suffix_output(void* plan, const void* x, const void* w, void* y,
                  std::int64_t rows) {
  error.clear();
  if (!plan) { error = "null regression plan"; return 0; }
  return static_cast<dm05::PublicQkvGemm*>(plan)->RunSuffixOutputProjection(
      x,w,y,rows,&error) ? 1 : 0;
}
int suffix_transpose(std::uint64_t stream, const void* x, void* y) {
  return static_cast<int>(dm05::TransposePublicLinearWeight(
      reinterpret_cast<cudaStream_t>(stream),
      static_cast<const std::uint16_t*>(x),static_cast<std::uint16_t*>(y),2048,1024));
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
    records = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        records.append(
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
                results=records,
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
    api = C.CDLL(str(out / "production.so"))
    api.public_qkv_create.argtypes = [C.c_uint64]
    api.public_qkv_create.restype = C.c_void_p
    api.public_qkv_error.restype = C.c_char_p
    api.public_qkv_destroy.argtypes = [C.c_void_p]
    api.suffix_output.argtypes = [C.c_void_p] * 4 + [C.c_int64]
    api.suffix_output.restype = C.c_int
    api.suffix_transpose.argtypes = [C.c_uint64, C.c_void_p, C.c_void_p]
    api.suffix_transpose.restype = C.c_int
    return api


def verify_record(path, record):
    common.require(
        path.stat().st_size == record["size_bytes"] and hash_file(path) == record["sha256"],
        f"Retained file identity differs: {path}",
    )


def observed_case(evidence, name, bundle_sha):
    root = evidence / name / "reference"
    ref = read_json(root / "reference.json")
    common.require(ref["bundle_sha256"] == bundle_sha, "Observer bundle differs")
    base = root / "case-000/boundaries"
    meta_path = base / "boundaries.json"
    verify_record(meta_path, ref["cases"][0]["layer_boundaries"])
    meta = read_json(meta_path)
    tensors = []
    identities = {}
    for key, columns in (
        ("suffix_layer_0_attention", 2048),
        ("suffix_layer_0_attention_projection", 1024),
    ):
        record = meta["tensors"][key]
        common.require(
            record["dtype"] == "torch.bfloat16"
            and record["shape"] == [1, 50, columns]
            and record["file"] == key + ".bf16",
            "Observer tensor contract differs",
        )
        path = base / record["file"]
        verify_record(path, record)
        tensors.append(common.read_bf16(path, (50, columns)))
        identities[key] = record
    return (
        *tensors,
        dict(
            reference=file_record(root / "reference.json"),
            boundaries=file_record(meta_path),
            tensors=identities,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "model", "evidence", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = load_bundle(args.bundle, require_parity=False)
    bundle_sha = hash_file(args.bundle / "manifest.json")
    model_sha = manifest["source"]["files"]["model.safetensors"]["sha256"]
    common.require(
        hash_file(args.model / "model.safetensors") == model_sha,
        "Actual source model identity differs",
    )
    sidecar = read_json(args.bundle / "runtime/weights.json")
    common.require(sidecar["source_model_sha256"] == model_sha, "Pack source differs")
    indexed = {t["name"]: t for t in sidecar["tensors"]}
    api = compile_library(args.source, args.out)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    weights, proof, cases, invalid, graphs = [], [], [], [], []
    plan = None
    generator = torch.Generator(device="cpu").manual_seed(20260916)
    try:
        with torch.no_grad(), torch.cuda.stream(stream):
            plan = api.public_qkv_create(stream.cuda_stream)
            common.require(bool(plan), api.public_qkv_error().decode())
            with (
                safe_open(
                    str(args.model / "model.safetensors"), framework="pt", device="cpu"
                ) as model,
                (args.bundle / "runtime/weights.dm05w").open("rb") as pack,
            ):
                for layer in range(34):
                    record = indexed[f"action.layers.{layer}.attn.o.weight"]
                    key = f"model.action_expert.layers.{layer}.self_attn.o_proj.weight"
                    common.require(
                        record["shape"] == [2048, 1024]
                        and record["dtype"] == "BF16"
                        and record["bytes"] == 2048 * 1024 * 2
                        and record["sources"] == [key],
                        "Packed layout/source differs",
                    )
                    original_cpu = model.get_tensor(key).contiguous()
                    common.require(
                        original_cpu.dtype == torch.bfloat16
                        and tuple(original_cpu.shape) == (1024, 2048),
                        "Source shape differs",
                    )
                    pack.seek(record["offset"])
                    raw = pack.read(record["bytes"])
                    common.require(
                        hashlib.sha256(raw).hexdigest() == record["sha256"]
                        and raw == common.bits(original_cpu.T.contiguous()),
                        "Pack bytes are not the actual source transpose",
                    )
                    packed = original_cpu.T.contiguous().cuda()
                    weight = torch.empty_like(packed.T, memory_format=torch.contiguous_format)
                    common.require(
                        api.suffix_transpose(
                            stream.cuda_stream, packed.data_ptr(), weight.data_ptr()
                        )
                        == 0,
                        "Transpose failed",
                    )
                    comparison = common.compare(weight, original_cpu)
                    common.require(comparison["bit_mismatches"] == 0, "GPU transpose differs")
                    proof.append(dict(layer=layer, packed_record=record, transpose=comparison))
                    weights.append(weight)
                    del packed

            # All graphs share one handle/workspace and two guarded buffer pairs.
            buffers = {}
            for rows in (10, 37, 50):
                x_storage = torch.full(
                    (rows * 2048 + 512,), 13, device="cuda", dtype=torch.bfloat16
                )
                y_storage = torch.full(
                    (rows * 1024 + 512,), 17, device="cuda", dtype=torch.bfloat16
                )
                buffers[rows] = (
                    x_storage,
                    y_storage,
                    x_storage[256:-256].view(rows, 2048),
                    y_storage[256:-256].view(rows, 1024),
                )

            def guard(rows):
                xs, ys, _, _ = buffers[rows]
                return bool(
                    torch.all(xs[:256] == 13)
                    and torch.all(xs[-256:] == 13)
                    and torch.all(ys[:256] == 17)
                    and torch.all(ys[-256:] == 17)
                )

            def launch(rows, layer):
                _, _, x, y = buffers[rows]
                common.require(
                    api.suffix_output(
                        plan,
                        x.data_ptr(),
                        weights[layer].data_ptr(),
                        y.data_ptr(),
                        rows,
                    )
                    == 1,
                    api.public_qkv_error().decode(),
                )

            def input_cpu(rows):
                return torch.randn(
                    (rows, 2048), generator=generator, dtype=torch.float32
                ).bfloat16()

            def compare_output(rows, target):
                _, _, _, y = buffers[rows]
                comparison = common.compare(y, target)
                comparison["guards_untouched"] = guard(rows)
                return comparison

            for name in ("original880", "full896", "long907"):
                cpu, observed, identity = observed_case(args.evidence, name, bundle_sha)
                _, _, x, y = buffers[50]
                x.copy_(cpu)
                y.fill_(7)
                launch(50, 0)
                direct = compare_output(50, F.linear(x, weights[0]))
                observer = compare_output(50, observed)
                graph = torch.cuda.CUDAGraph()
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    launch(50, 0)
                replay = []
                try:
                    for iteration in range(3):
                        if iteration == 2:
                            x.copy_(cpu * 0.5)
                        target = F.linear(x, weights[0])
                        y.fill_(7)
                        graph.replay()
                        replay.append(
                            dict(
                                changed_input=iteration == 2,
                                comparison=compare_output(50, target),
                            )
                        )
                finally:
                    stream.synchronize()
                    graph.reset()
                cases.append(
                    dict(
                        name=name,
                        rows=50,
                        layer=0,
                        identity=identity,
                        direct=direct,
                        observer=observer,
                        graph=replay,
                    )
                )

            # 68 simultaneously retained graphs; no allocation or stream rebinding
            # inside the production API. Replay in A/B/reverse/A order with new data.
            for layer in range(34):
                for rows in (10, 37, 50):
                    _, _, x, y = buffers[rows]
                    x.copy_(input_cpu(rows))
                    target = F.linear(x, weights[layer])
                    y.fill_(7)
                    launch(rows, layer)
                    direct = compare_output(rows, target)
                    graph = torch.cuda.CUDAGraph()
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        launch(rows, layer)
                    case = dict(
                        name=f"layer-{layer:02d}-M{rows}",
                        rows=rows,
                        layer=layer,
                        direct=direct,
                        graph=[],
                    )
                    cases.append(case)
                    graphs.append((graph, rows, layer, case))
            for iteration in range(3):
                ordered = graphs if iteration != 1 else list(reversed(graphs))
                for graph, rows, layer, case in ordered:
                    _, _, x, y = buffers[rows]
                    x.copy_(input_cpu(rows))
                    target = F.linear(x, weights[layer])
                    y.fill_(7)
                    graph.replay()
                    case["graph"].append(
                        dict(
                            iteration=iteration,
                            changed_input=True,
                            comparison=compare_output(rows, target),
                        )
                    )
                print(f"34 weights x M10/50 Graph round {iteration + 1} done", flush=True)

            xs, ys, x, y = buffers[50]
            p, w, o = x.data_ptr(), weights[0].data_ptr(), y.data_ptr()
            specs = [
                ("null_input", 0, w, o, 50),
                ("null_weight", p, 0, o, 50),
                ("null_output", p, w, 0, 50),
            ]
            specs += [(f"invalid_M{rows}", p, w, o, rows) for rows in (-1, 0, 9, 11, 49, 51, 1024)]
            specs += [
                ("output_alias_input", p, w, p, 50),
                ("output_alias_weight", p, w, w, 50),
                ("output_partial_input", p, w, p + 2, 50),
                ("output_partial_weight", p, w, w + 2, 50),
                ("input_alias_weight", w, w, o, 50),
                ("odd_input", p + 1, w, o, 50),
                ("odd_weight", p, w + 1, o, 50),
                ("odd_output", p, w, o + 1, 50),
                ("wrapping_input", 2 ** (C.sizeof(C.c_void_p) * 8) - 2, w, o, 50),
            ]
            for name, a, b, c, rows in specs:
                y.fill_(7)
                # Snapshot actual alias targets, including source weights and guards.
                before = tuple(common.bits(t) for t in (xs, weights[0], ys))
                status = api.suffix_output(plan, a, b, c, rows)
                stream.synchronize()
                untouched = before == tuple(common.bits(t) for t in (xs, weights[0], ys))
                invalid.append(
                    dict(
                        name=name,
                        rejected=status == 0,
                        untouched=untouched,
                        error=api.public_qkv_error().decode(),
                    )
                )

            comparisons = [c["direct"] for c in cases]
            comparisons += [c["observer"] for c in cases if "observer" in c]
            comparisons += [g["comparison"] for c in cases for g in c["graph"]]
            passed = all(
                c["bit_mismatches"] == 0 and c["guards_untouched"] for c in comparisons
            ) and all(c["rejected"] and c["untouched"] for c in invalid)
            write_json(
                args.out / "result.json",
                dict(
                    schema_version=1,
                    created_at_utc8=utc8_now(),
                    passed=passed,
                    artifact_bundle_sha256=bundle_sha,
                    source_model_sha256=model_sha,
                    script=file_record(__file__),
                    helper=file_record(common.__file__),
                    production_library=file_record(args.out / "production.so"),
                    weight_proof=proof,
                    cases=cases,
                    invalid=invalid,
                    compared_output_elements=sum(c["elements"] for c in comparisons),
                    compared_transpose_elements=sum(c["transpose"]["elements"] for c in proof),
                    cache_payload_bytes=sum(t.numel() * t.element_size() for t in weights),
                    retained_graph_count=len(graphs),
                    environment=dict(
                        torch=torch.__version__,
                        torch_git=torch.version.git_version,
                        cuda=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(),
                        bf16_reduced_precision_reduction=True,
                        allow_tf32=False,
                    ),
                    scope="Actual production C++ and CUDA operators, three retained same-input observers, "
                    "34 actual RoboTwin2 weights at M10/50, 68 shared-workspace graphs. "
                    "Not full-model parity, LIBERO model coverage or a latency benchmark.",
                ),
            )
            common.require(passed, "Suffix O operator regression failed; see result.json")
            print("PASS: suffix O production operator regression", flush=True)
    finally:
        stream.synchronize()
        for graph, *_ in graphs:
            graph.reset()
        graphs.clear()
        if plan:
            api.public_qkv_destroy(plan)


if __name__ == "__main__":
    main()
