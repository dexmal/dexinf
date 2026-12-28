"""Real public BF16 MLP class/transpose regression, separate from model parity."""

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
    '#include "dm05_cublaslt.h"\n#include "dm05_public_transpose.h"\n#include "dm05_prefix_mlp_bf16.h"',
).replace(
    "void public_qkv_destroy(void* plan)",
    r"""
int mlp_run(void* plan, const void* x, const void* w, void* y,
            std::int64_t rows, std::int64_t bucket, std::int64_t k, std::int64_t n) {
  if (!plan) return 0;
  return static_cast<dm05::PublicQkvGemm*>(plan)->RunPrefixMlpProjection(x,w,y,rows,bucket,k,n,&error) ? 1 : 0;
}
int transpose(std::uint64_t stream, const void* x, void* y, std::size_t k, std::size_t n) {
  return static_cast<int>(dm05::TransposePublicLinearWeight(reinterpret_cast<cudaStream_t>(stream),
      static_cast<const std::uint16_t*>(x),static_cast<std::uint16_t*>(y),k,n));
}
int activation(std::uint64_t stream, const void* gate, const void* up, void* out, std::size_t elements) {
  return static_cast<int>(dm05::PrefixGeluMultiplyBf16(gate,up,out,elements,reinterpret_cast<cudaStream_t>(stream)));
}
void public_qkv_destroy(void* plan)""",
)


def compile_library(source, out):
    native = source / "runtime/native/dm05"
    (out / "wrapper.cpp").write_text(WRAPPER)
    sources = [
        native / "src/dm05_public_transpose.cu",
        source / "runtime/kernels/dm05/cuda/dm05_prefix_mlp_bf16.cu",
    ]
    commands = []
    for i, path in enumerate(sources):
        commands.append(
            [
                "/usr/local/cuda/bin/nvcc",
                "-std=c++17",
                "-O3",
                "--fmad=false",
                "-arch=sm_89",
                "-Xcompiler=-fPIC",
                "-I" + str(native / "include"),
                "-c",
                str(path),
                "-o",
                str(out / f"kernel{i}.o"),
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
            str(out / "wrapper.cpp"),
            str(native / "src/dm05_cublaslt.cpp"),
            *common.common_cublaslt_inputs(native)[1],
            str(out / "kernel0.o"),
            str(out / "kernel1.o"),
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcublas",
            "-lcublasLt",
            "-lcudart",
            "-o",
            str(out / "production.so"),
        ]
    )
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
                    for p in sources
                    + [
                        native / "src/dm05_cublaslt.cpp",
                        native / "include/dm05_cublaslt.h",
                        *common.common_cublaslt_inputs(native)[2],
                        native / "include/dm05_public_transpose.h",
                    ]
                },
            ),
        )
        common.require(result.returncode == 0, "Production compilation failed")
    api = C.CDLL(str(out / "production.so"))
    api.public_qkv_create.argtypes = [C.c_uint64]
    api.public_qkv_create.restype = C.c_void_p
    api.public_qkv_error.restype = C.c_char_p
    api.public_qkv_destroy.argtypes = [C.c_void_p]
    api.mlp_run.argtypes = [C.c_void_p] * 4 + [C.c_int64] * 4
    api.mlp_run.restype = C.c_int
    api.transpose.argtypes = [
        C.c_uint64,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_size_t,
    ]
    api.transpose.restype = C.c_int
    api.activation.argtypes = [
        C.c_uint64,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
    ]
    api.activation.restype = C.c_int
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "bundle", "model", "evidence", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = load_bundle(args.bundle, require_parity=False)
    model_sha = manifest["source"]["files"]["model.safetensors"]["sha256"]
    common.require(
        hash_file(args.model / "model.safetensors") == model_sha,
        "Source weights mismatch",
    )
    sidecar = read_json(args.bundle / "runtime/weights.json")
    common.require(sidecar["source_model_sha256"] == model_sha, "Pack source mismatch")
    indexed = {t["name"]: t for t in sidecar["tensors"]}
    api = compile_library(args.source, args.out)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cache = []
    proof = []
    cases = []
    invalid = []
    plan = None
    memory = []

    def memory_record(label):
        stream.synchronize()
        free, total = torch.cuda.mem_get_info()
        memory.append(
            dict(
                label=label,
                device_total_bytes=total,
                device_free_bytes=free,
                torch_allocated_bytes=torch.cuda.memory_allocated(),
                torch_reserved_bytes=torch.cuda.memory_reserved(),
            )
        )

    try:
        with torch.cuda.stream(stream), torch.no_grad():
            plan = api.public_qkv_create(stream.cuda_stream)
            common.require(bool(plan), api.public_qkv_error().decode())
            memory_record("before_102_cache_allocations")
            with (
                safe_open(
                    str(args.model / "model.safetensors"), framework="pt", device="cpu"
                ) as model,
                (args.bundle / "runtime/weights.dm05w").open("rb") as pack,
            ):
                for layer in range(34):
                    layer_cache = {}
                    for role in ("gate", "up", "down"):
                        key = (
                            f"model.vlm.model.language_model.layers.{layer}.mlp.{role}_proj.weight"
                        )
                        original_cpu = model.get_tensor(key).contiguous()
                        n, k = original_cpu.shape
                        common.require(
                            original_cpu.dtype == torch.bfloat16
                            and (k, n) in {(2560, 10240), (10240, 2560)},
                            "Unsupported source shape",
                        )
                        rec = indexed[f"language.layers.{layer}.mlp.{role}.weight"]
                        common.require(
                            rec["shape"] == [k, n] and rec["dtype"] == "BF16",
                            "Incorrect packed layout",
                        )
                        pack.seek(rec["offset"])
                        payload = pack.read(rec["bytes"])
                        common.require(
                            hashlib.sha256(payload).hexdigest() == rec["sha256"],
                            "Pack tensor hash differs",
                        )
                        common.require(
                            payload == common.bits(original_cpu.T.contiguous()),
                            "Source/packed transpose differs",
                        )
                        packed = original_cpu.T.contiguous().cuda()
                        original = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
                        common.require(
                            api.transpose(
                                stream.cuda_stream,
                                packed.data_ptr(),
                                original.data_ptr(),
                                k,
                                n,
                            )
                            == 0,
                            "Transpose launch failed",
                        )
                        stream.synchronize()
                        comparison = common.compare(original, original_cpu)
                        common.require(
                            comparison["bit_mismatches"] == 0,
                            "Production transpose differs from source",
                        )
                        proof.append(
                            dict(
                                layer=layer,
                                role=role,
                                packed_record=rec,
                                transpose=comparison,
                            )
                        )
                        layer_cache[role] = original
                        del packed
                    cache.append(layer_cache)
            del original, original_cpu, payload, layer_cache
            memory_record("all_102_original_weight_buffers_retained")
            weights = cache[0]

            def launch(x, gate, up, hidden, output, rows, bucket):
                for role, target in [("gate", gate), ("up", up)]:
                    common.require(
                        api.mlp_run(
                            plan,
                            x.data_ptr(),
                            weights[role].data_ptr(),
                            target.data_ptr(),
                            rows,
                            bucket,
                            2560,
                            10240,
                        )
                        == 1,
                        api.public_qkv_error().decode(),
                    )
                common.require(
                    api.activation(
                        stream.cuda_stream,
                        gate.data_ptr(),
                        up.data_ptr(),
                        hidden.data_ptr(),
                        bucket * 10240,
                    )
                    == 0,
                    "Activation failed",
                )
                common.require(
                    api.mlp_run(
                        plan,
                        hidden.data_ptr(),
                        weights["down"].data_ptr(),
                        output.data_ptr(),
                        rows,
                        bucket,
                        10240,
                        2560,
                    )
                    == 1,
                    api.public_qkv_error().decode(),
                )

            specs = [
                ("original880", 880, 896),
                ("full896", 896, 896),
                ("long907", 907, 1024),
            ]
            specs += [
                (f"shape-{bucket}-{rows}", rows, bucket)
                for bucket in (576, 704, 768, 896, 1024)
                for rows in (1, bucket - 1, bucket)
            ]
            generator = torch.Generator(device="cpu").manual_seed(20260916)
            for name, rows, bucket in specs:
                observed = None
                if name.startswith("shape-"):
                    cpu = torch.randn(
                        (bucket, 2560), generator=generator, dtype=torch.float32
                    ).bfloat16()
                else:
                    base = args.evidence / name
                    cpu = common.read_bf16(
                        base / "native-dump/prefix_layer_0_mlp_input.bf16",
                        (bucket, 2560),
                    )
                    ref = base / "reference/case-000/boundaries"
                    common.require(
                        common.bits(cpu[:rows])
                        == common.bits(
                            common.read_bf16(ref / "prefix_layer_0_mlp_input.bf16", (rows, 2560))
                        ),
                        "Real inputs differ",
                    )
                    observed = common.read_bf16(
                        ref / "prefix_layer_0_mlp_output.bf16", (rows, 2560)
                    )
                x = cpu.cuda()
                gate = torch.empty((bucket, 10240), device="cuda", dtype=torch.bfloat16)
                up = torch.empty_like(gate)
                hidden = torch.empty_like(gate)
                output = torch.empty((bucket, 2560), device="cuda", dtype=torch.bfloat16)

                def expected():
                    g = F.linear(x[:rows], weights["gate"])
                    u = F.linear(x[:rows], weights["up"])
                    h = F.gelu(g, approximate="tanh") * u
                    return g, u, h, F.linear(h, weights["down"])

                oracle = expected()
                for tensor in (gate, up, hidden, output):
                    tensor.fill_(7)
                launch(x, gate, up, hidden, output, rows, bucket)
                direct = {
                    key: common.compare(actual[:rows], target)
                    for key, actual, target in zip(
                        ("gate", "up", "hidden", "down"),
                        (gate, up, hidden, output),
                        oracle,
                    )
                }
                observation = (
                    common.compare(output[:rows], observed) if observed is not None else None
                )
                tail = int(
                    sum(torch.count_nonzero(t[rows:]).item() for t in (gate, up, hidden, output))
                )
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    launch(x, gate, up, hidden, output, rows, bucket)
                replay = []
                try:
                    for iteration in range(3):
                        if iteration == 2:
                            x.mul_(0.5)
                        target = expected()
                        for tensor in (gate, up, hidden, output):
                            tensor.fill_(7)
                        graph.replay()
                        graph_boundaries = {
                            key: common.compare(actual[:rows], wanted)
                            for key, actual, wanted in zip(
                                ("gate", "up", "hidden", "down"),
                                (gate, up, hidden, output),
                                target,
                            )
                        }
                        replay.append(
                            dict(
                                changed_input=iteration == 2,
                                down=graph_boundaries["down"],
                                boundaries=graph_boundaries,
                                tail_nonzero=int(
                                    sum(
                                        torch.count_nonzero(t[rows:]).item()
                                        for t in (gate, up, hidden, output)
                                    )
                                ),
                            )
                        )
                finally:
                    stream.synchronize()
                    graph.reset()
                case = dict(
                    name=name,
                    rows=rows,
                    bucket=bucket,
                    direct=direct,
                    observer=observation,
                    tail_nonzero=tail,
                    graph=replay,
                )
                cases.append(case)
                write_json(
                    args.out / "partial.json",
                    dict(cases=cases, weight_proof=proof, memory=memory),
                )
                print(name, direct["down"]["bit_mismatches"], flush=True)

            pointers = (x.data_ptr(), weights["gate"].data_ptr(), output.data_ptr())
            for label, a, w, y, rows, bucket, k, n in [
                ("null_input", 0, pointers[1], pointers[2], 1, 1024, 2560, 10240),
                ("null_weight", pointers[0], 0, pointers[2], 1, 1024, 2560, 10240),
                ("null_output", pointers[0], pointers[1], 0, 1, 1024, 2560, 10240),
                (
                    "input_alias",
                    pointers[0],
                    pointers[1],
                    pointers[0],
                    1,
                    1024,
                    2560,
                    10240,
                ),
                (
                    "weight_alias",
                    pointers[0],
                    pointers[1],
                    pointers[1],
                    1,
                    1024,
                    2560,
                    10240,
                ),
                ("zero_rows", *pointers, 0, 1024, 2560, 10240),
                ("negative_rows", *pointers, -1, 1024, 2560, 10240),
                ("over_bucket", *pointers, 1025, 1024, 2560, 10240),
                ("unsupported_bucket", *pointers, 1, 1023, 2560, 10240),
                ("unsupported_dimensions", *pointers, 1, 1024, 2561, 10240),
            ]:
                output.fill_(7)
                watched = (
                    x
                    if label == "input_alias"
                    else weights["gate"]
                    if label == "weight_alias"
                    else None
                )
                before = common.bits(watched) if watched is not None else None
                status = api.mlp_run(plan, a, w, y, rows, bucket, k, n)
                stream.synchronize()
                alias_untouched = watched is None or common.bits(watched) == before
                invalid.append(
                    dict(
                        name=label,
                        rejected=status == 0,
                        untouched=bool(torch.all(output == 7)) and alias_untouched,
                        actual_alias_target_untouched=alias_untouched,
                    )
                )
            for label, a, y, k, n in [
                ("null", 0, output.data_ptr(), 2560, 10240),
                ("alias", x.data_ptr(), x.data_ptr(), 2560, 10240),
                ("unsupported", x.data_ptr(), output.data_ptr(), 2561, 10240),
            ]:
                output.fill_(7)
                before = common.bits(x) if label == "alias" else None
                status = api.transpose(stream.cuda_stream, a, y, k, n)
                stream.synchronize()
                alias_untouched = before is None or common.bits(x) == before
                invalid.append(
                    dict(
                        name="transpose_" + label,
                        rejected=status != 0,
                        untouched=bool(torch.all(output == 7)) and alias_untouched,
                        actual_alias_target_untouched=alias_untouched,
                    )
                )
            memory_record("after_operator_regressions")
            passed = all(
                all(v["bit_mismatches"] == 0 for v in c["direct"].values())
                and c["tail_nonzero"] == 0
                and (c["observer"] is None or c["observer"]["bit_mismatches"] == 0)
                and all(
                    all(v["bit_mismatches"] == 0 for v in g["boundaries"].values())
                    and g["tail_nonzero"] == 0
                    for g in c["graph"]
                )
                for c in cases
            )
            passed = passed and all(v["rejected"] and v["untouched"] for v in invalid)
            result = dict(
                schema_version=1,
                created_at_utc8=utc8_now(),
                passed=passed,
                artifact_bundle_sha256=hash_file(args.bundle / "manifest.json"),
                source_model_sha256=model_sha,
                weight_proof=proof,
                cases=cases,
                invalid=invalid,
                memory=memory,
                cache_payload_bytes=sum(
                    t.numel() * t.element_size() for layer in cache for t in layer.values()
                ),
                production_library=file_record(args.out / "production.so"),
                script=file_record(__file__),
                scope="Production operators with Torch-owned buffers; 102 real weight caches retained. Not a new full bundle, whole-model 64-graph peak, parity approval or latency benchmark.",
            )
            write_json(args.out / "result.json", result)
            common.require(passed, "Public prefix MLP regression failed")
    finally:
        stream.synchronize()
        if plan:
            api.public_qkv_destroy(plan)


if __name__ == "__main__":
    main()
