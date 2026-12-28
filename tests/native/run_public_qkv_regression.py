"""Compile and exercise the production PublicQkvGemm class on real CUDA inputs.

This is an operator regression. It never marks a model or bundle parity passed.
The wrapper only exposes the real C++ class through a C ABI for Torch-owned
buffers; projection math remains in runtime/native/dm05/src/dm05_cublaslt.cpp.
"""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dexinf.artifacts import (  # noqa: E402
    file_record,
    hash_file,
    load_bundle,
    read_json,
    utc8_now,
    write_json,
)

WRAPPER = r"""
#include "dm05_cublaslt.h"
#include <cstdint>
#include <exception>
#include <string>
namespace { thread_local std::string error; }
extern "C" {
const char* public_qkv_error() { return error.c_str(); }
void* public_qkv_create(std::uint64_t stream) {
  try {
    error.clear();
    return dm05::PublicQkvGemm::Create(
        reinterpret_cast<cudaStream_t>(stream), &error).release();
  } catch (const std::exception& value) { error = value.what(); return nullptr; }
}
int public_qkv_run(void* plan, const void* input, const void* weight,
                   void* output, std::int64_t rows, std::int64_t hidden) {
  error.clear();
  if (plan == nullptr) { error = "null regression plan"; return 0; }
  return static_cast<dm05::PublicQkvGemm*>(plan)->Run(
      input, weight, output, rows, hidden, &error) ? 1 : 0;
}
void public_qkv_destroy(void* plan) {
  delete static_cast<dm05::PublicQkvGemm*>(plan);
}
}
"""


def common_cublaslt_inputs(native):
    """Compiler flags, sources/libs and provenance for the common cuBLASLt owner.

    Inputs come from the SAME selected checkout and only when its
    dm05_cublaslt.h consumes the common owner; a frozen checkout predating it
    compiles unchanged and never borrows today's common sources.
    """
    header = (native / "include/dm05_cublaslt.h").read_text()
    if '"dexinf/cuda/cublaslt_handle.h"' not in header:
        return [], [], []
    owner = native.parent / "common/cuda"
    return (
        ["-I" + str(owner / "include")],
        # The owner enters/queries driver contexts: link libcuda explicitly.
        [str(owner / "src/cublaslt_handle.cpp"), "-L/usr/local/cuda/lib64/stubs", "-lcuda"],
        [
            owner / "include/dexinf/cuda/cublaslt_handle.h",
            owner / "include/dexinf/cuda/context.h",
            owner / "src/cublaslt_handle.cpp",
        ],
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bits(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def compare(actual, expected):
    require(actual.dtype == expected.dtype == torch.bfloat16, "Compare original BF16 values")
    require(actual.shape == expected.shape, "Compared shapes differ")
    a = actual.detach().cpu().contiguous()
    b = expected.detach().cpu().contiguous()
    difference = (a.float() - b.float()).abs()
    return {
        "shape": list(a.shape),
        "elements": a.numel(),
        "bit_mismatches": int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        "max_abs": float(difference.max()) if bool(torch.isfinite(difference).all()) else None,
        "actual_sha256": hashlib.sha256(bits(a)).hexdigest(),
        "expected_sha256": hashlib.sha256(bits(b)).hexdigest(),
    }


def read_bf16(path, shape):
    raw = Path(path).read_bytes()
    require(len(raw) == int(np.prod(shape)) * 2, f"Unexpected BF16 file size: {path}")
    value = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy()).view(torch.bfloat16)
    return value.reshape(shape)


def compile_library(source, output):
    native = source / "runtime/native/dm05"
    wrapper = output / "wrapper.cpp"
    wrapper.write_text(WRAPPER)
    library = output / "public_qkv_production.so"
    command = [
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
        *common_cublaslt_inputs(native)[0],
        str(wrapper),
        str(native / "src/dm05_cublaslt.cpp"),
        *common_cublaslt_inputs(native)[1],
        "-L/usr/local/cuda/lib64",
        "-Wl,-rpath,/usr/local/cuda/lib64",
        "-lcublasLt",
        "-lcublas",
        "-lcudart",
        "-o",
        str(library),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    write_json(
        output / "compilation.json",
        {
            "at_utc8": utc8_now(),
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "production_source": file_record(native / "src/dm05_cublaslt.cpp"),
            "production_header": file_record(native / "include/dm05_cublaslt.h"),
            **{"common_" + p.name: file_record(p) for p in common_cublaslt_inputs(native)[2]},
        },
    )
    require(completed.returncode == 0, "Production QKV class compilation failed")
    result = ctypes.CDLL(str(library))
    result.public_qkv_create.argtypes = [ctypes.c_uint64]
    result.public_qkv_create.restype = ctypes.c_void_p
    result.public_qkv_error.argtypes = []
    result.public_qkv_error.restype = ctypes.c_char_p
    result.public_qkv_run.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2
    result.public_qkv_run.restype = ctypes.c_int
    result.public_qkv_destroy.argtypes = [ctypes.c_void_p]
    result.public_qkv_destroy.restype = None
    return result, file_record(library)


def load_weights(model, bundle, manifest):
    pack = bundle / "runtime/weights.dm05w"
    sidecar = read_json(bundle / "runtime/weights.json")
    raw_source = manifest["source"]["files"]["model.safetensors"]["sha256"]
    require(sidecar["source_model_sha256"] == raw_source, "Pack source differs from bundle")
    require(
        hash_file(model / "model.safetensors") == raw_source,
        "Actual source weights differ",
    )
    require(
        sidecar["pack_sha256"] == manifest["files"]["runtime/weights.dm05w"]["sha256"],
        "Pack sidecar identity differs",
    )
    records = {record["name"]: record for record in sidecar["tensors"]}
    result = {}
    with safe_open(str(model / "model.safetensors"), framework="pt", device="cpu") as source:
        for kind, namespace, name, hidden in (
            (
                "prefix",
                "model.vlm.model.language_model.layers.0.self_attn",
                "language.layers.0.attn.qkv.weight",
                2560,
            ),
            (
                "suffix",
                "model.action_expert.layers.0.self_attn",
                "action.layers.0.attn.qkv.weight",
                1024,
            ),
        ):
            original = [
                source.get_tensor(f"{namespace}.{letter}_proj.weight").contiguous()
                for letter in "qkv"
            ]
            require(
                [list(value.shape) for value in original]
                == [[2048, hidden], [1024, hidden], [1024, hidden]],
                f"Unexpected source QKV shapes: {kind}",
            )
            require(
                all(value.dtype == torch.bfloat16 for value in original),
                "Source must be BF16",
            )
            record = records[name]
            require(
                record["dtype"] == "BF16" and record["shape"] == [hidden, 4096],
                "Packed QKV layout differs",
            )
            with pack.open("rb") as stream:
                stream.seek(record["offset"])
                raw = stream.read(record["bytes"])
            require(
                len(raw) == hidden * 4096 * 2
                and hashlib.sha256(raw).hexdigest() == record["sha256"],
                "Actual packed QKV tensor differs from sidecar",
            )
            expected_pack = torch.cat(original, dim=0).T.contiguous()
            require(
                raw == bits(expected_pack),
                "Actual packed QKV is not the transpose/concatenation of source",
            )
            packed = (
                torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy())
                .view(torch.bfloat16)
                .reshape(hidden, 4096)
            )
            result[kind] = {
                "original": [value.cuda() for value in original],
                "packed": packed.cuda(),
                "record": {
                    "pack_tensor": name,
                    "tensor_sha256": record["sha256"],
                    "source_keys": [f"{namespace}.{letter}_proj.weight" for letter in "qkv"],
                },
            }
    return result


def run(args):
    require(not args.out.exists(), "Refusing to overwrite regression evidence")
    args.out.mkdir(parents=True)
    require(torch.cuda.is_available(), "Real CUDA is required")
    manifest = load_bundle(args.bundle, require_parity=False)
    require(
        manifest["model_id"] == "dm05-robotwin2" and manifest["variant"] == "snapflow1",
        "Real fixtures belong to the public RoboTwin student",
    )
    record = {
        "schema_version": 1,
        "kind": "production_public_qkv_regression",
        "status": "running",
        "created_at_utc8": utc8_now(),
        "script": file_record(Path(__file__)),
        "bundle_manifest": file_record(args.bundle / "manifest.json"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "scope": "Production C++ class, real pack/source tensors; full-model parity remains pending",
    }
    write_json(args.out / "result.json", record)
    original_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    api, library_record = compile_library(args.source, args.out)
    plan = None
    cases = []
    try:
        weights = load_weights(args.model, args.bundle, manifest)
        stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            plan = api.public_qkv_create(stream.cuda_stream)
            require(bool(plan), f"Create failed: {api.public_qkv_error().decode()}")
            real = [
                (
                    "suffix50",
                    "suffix",
                    50,
                    50,
                    1024,
                    args.evidence / "student-bf16-qknorm-fixed-dump/suffix_layer_0_prenorm.bf16",
                    args.evidence
                    / "student-bf16-qknorm-fixed-reference/case-000/boundaries/suffix_layer_0_qkv.bf16",
                ),
                (
                    "prefix880_bucket896",
                    "prefix",
                    896,
                    880,
                    2560,
                    args.evidence / "student-bf16-qknorm-fixed-dump/prefix_layer_0_prenorm.bf16",
                    args.evidence
                    / "student-bf16-qknorm-fixed-reference/case-000/boundaries/prefix_layer_0_qkv.bf16",
                ),
                (
                    "prefix896_bucket896",
                    "prefix",
                    896,
                    896,
                    2560,
                    args.evidence / "extra-cases/case-000-dump/prefix_layer_0_prenorm.bf16",
                    args.evidence
                    / "extra-cases/reference/case-000/boundaries/prefix_layer_0_qkv.bf16",
                ),
                (
                    "prefix907_bucket1024",
                    "prefix",
                    1024,
                    907,
                    2560,
                    args.evidence / "extra-cases/case-001-dump/prefix_layer_0_prenorm.bf16",
                    args.evidence
                    / "extra-cases/reference/case-001/boundaries/prefix_layer_0_qkv.bf16",
                ),
            ]
            generator = torch.Generator(device="cpu").manual_seed(20260915)
            items = []
            for name, kind, rows, valid, hidden, input_path, reference_path in real:
                items.append(
                    (
                        name,
                        kind,
                        read_bf16(input_path, (rows, hidden)),
                        valid,
                        read_bf16(reference_path, (valid, 4096)),
                        {
                            "input": file_record(input_path),
                            "observed_qkv": file_record(reference_path),
                        },
                    )
                )
            for rows in (576, 704, 768, 896, 1024):
                items.append(
                    (
                        f"random_prefix{rows}",
                        "prefix",
                        torch.randn(rows, 2560, generator=generator).to(torch.bfloat16),
                        rows,
                        None,
                        {"cpu_random_seed": 20260915},
                    )
                )
            items.append(
                (
                    "random_suffix10",
                    "suffix",
                    torch.randn(10, 1024, generator=generator).to(torch.bfloat16),
                    10,
                    None,
                    {"cpu_random_seed": 20260915},
                )
            )
            for name, kind, cpu_input, valid, observed, provenance in items:
                x = cpu_input.cuda()
                rows, hidden = x.shape
                packed = weights[kind]["packed"]
                expected = torch.cat(
                    [torch.nn.functional.linear(x, weight) for weight in weights[kind]["original"]],
                    dim=-1,
                )
                output = torch.full((rows, 4096), float("nan"), device="cuda", dtype=torch.bfloat16)

                def call(x=x, packed=packed, output=output, rows=rows, hidden=hidden):
                    status = api.public_qkv_run(
                        plan,
                        x.data_ptr(),
                        packed.data_ptr(),
                        output.data_ptr(),
                        rows,
                        hidden,
                    )
                    require(status == 1, f"Run failed: {api.public_qkv_error().decode()}")

                call()
                stream.synchronize()
                first = compare(output, expected)
                observed_cmp = compare(output[:valid], observed) if observed is not None else None
                case = {
                    "name": name,
                    "rows": rows,
                    "valid_rows": valid,
                    "hidden": hidden,
                    "input_sha256": hashlib.sha256(bits(cpu_input)).hexdigest(),
                    "provenance": provenance,
                    "direct_vs_separate_torch": first,
                    "vs_observed_public_qkv": observed_cmp,
                    "graph_replays": [],
                    "_input": x,
                    "_output": output,
                    "_expected": expected,
                    "_call": call,
                }
                cases.append(case)
                require(
                    first["bit_mismatches"] == 0
                    and (observed_cmp is None or observed_cmp["bit_mismatches"] == 0),
                    f"Production class numerical mismatch in {name}",
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    call()
                case["_graph"] = graph
            # Reject before enqueue; the poisoned output must stay unchanged.
            case = cases[0]
            x, output = case["_input"], case["_output"]
            packed = weights["suffix"]["packed"]
            output.fill_(3.5)
            invalid = [
                (0, packed.data_ptr(), output.data_ptr(), 50, 1024),
                (x.data_ptr(), 0, output.data_ptr(), 50, 1024),
                (x.data_ptr(), packed.data_ptr(), 0, 50, 1024),
                (x.data_ptr(), packed.data_ptr(), output.data_ptr(), 0, 1024),
                (x.data_ptr(), packed.data_ptr(), output.data_ptr(), -1, 1024),
                (x.data_ptr(), packed.data_ptr(), output.data_ptr(), 1025, 1024),
                (x.data_ptr(), packed.data_ptr(), output.data_ptr(), 50, 1023),
                (x.data_ptr(), packed.data_ptr(), output.data_ptr(), 50, 2561),
            ]
            for arguments in invalid:
                require(
                    api.public_qkv_run(plan, *arguments) == 0 and api.public_qkv_error(),
                    "Invalid call was accepted",
                )
            stream.synchronize()
            require(bool((output == 3.5).all()), "Rejected call changed the output")
            record["invalid_calls_rejected_without_output_write"] = len(invalid)
            # All graphs retain the same private 32MiB workspace/handle.
            # Alternate shapes and revisit older captures to exercise lifetime.
            for iteration in range(3):
                ordered = cases if iteration % 2 == 0 else list(reversed(cases))
                for case in ordered:
                    case["_output"].fill_(float("nan"))
                    case["_graph"].replay()
                    stream.synchronize()
                    comparison = compare(case["_output"], case["_expected"])
                    case["graph_replays"].append(comparison)
                    require(
                        comparison["bit_mismatches"] == 0,
                        f"Graph replay changed {case['name']}",
                    )
            for case in cases[:4]:
                destination = args.out / f"{case['name']}.bf16"
                destination.write_bytes(bits(case["_output"]))
                case["output_file"] = file_record(destination)
            stream.synchronize()
            for case in cases:
                case["_graph"].reset()
            record.update(
                status="passed",
                compiled_library=library_record,
                source_pack_tensors={key: value["record"] for key, value in weights.items()},
                cases=[
                    {key: value for key, value in case.items() if not key.startswith("_")}
                    for case in cases
                ],
                total_direct_elements=sum(
                    case["direct_vs_separate_torch"]["elements"] for case in cases
                ),
                graph_replays_per_case=3,
                shared_workspace_bytes=32 << 20,
                torch_allow_bf16_reduced_precision_reduction=True,
            )
    except Exception as error:
        record.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            cases=[
                {key: value for key, value in case.items() if not key.startswith("_")}
                for case in cases
            ],
        )
        raise
    finally:
        if plan:
            torch.cuda.synchronize()
            for case in cases:
                if "_graph" in case:
                    case["_graph"].reset()
            api.public_qkv_destroy(plan)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_reduction
        record["completed_at_utc8"] = utc8_now()
        write_json(args.out / "result.json", record)
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "bundle", "evidence", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
