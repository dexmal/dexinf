"""GPU regression for the public Gemma3 post-FFN norm/residual CUDA API.

Uses actual source/pack norm weights and real matched BF16 boundaries. Optional
FP8 arguments add an isolated same-input check on captured FP8 MLP output; that
check does not claim full-model FP8 parity. All five static buckets are covered.
"""

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
from pathlib import Path
import subprocess

import torch
from safetensors import safe_open
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def tensor_bytes(value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def compare(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    delta = (actual.float() - expected.float()).abs()
    return {
        "elements": actual.numel(),
        "bit_mismatches": int((actual.view(torch.int16) != expected.view(torch.int16)).sum()),
        "numeric_mismatches": int((actual != expected).sum()),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "finite": bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()),
    }


def exact(actual, expected):
    result = compare(actual, expected)
    assert result["finite"] and result["bit_mismatches"] == 0, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--fp8-bundle", type=Path)
    parser.add_argument("--fp8-dump", type=Path)
    parser.add_argument("--fp8-actions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any((args.fp8_bundle, args.fp8_dump, args.fp8_actions)) and not all(
        (args.fp8_bundle, args.fp8_dump, args.fp8_actions)
    ):
        parser.error("All three FP8 arguments must be supplied together")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_grad_enabled(False)
    torch.manual_seed(20260916)
    assert torch.cuda.device_count() == 1, "Assign exactly one GPU"
    source = args.source.resolve()
    production = source / "runtime/native/dm05"
    wrapper = args.out / "wrapper.cu"
    wrapper.write_text("""#include "dm05_public_prefix_postnorm.h"
extern "C" int run(const void* x, const void* r, const void* w,
 void* y, size_t rows, void* stream) {
 return (int)dm05::PublicPrefixPostFeedForwardNorm(x,r,w,y,rows,(cudaStream_t)stream);
}
""")
    library = args.out / "production.so"
    command = [
        "/usr/local/cuda/bin/nvcc",
        "-std=c++17",
        "-O3",
        "--fmad=false",
        "--ftz=false",
        "-arch=sm_89",
        "-shared",
        "-Xcompiler=-fPIC",
        "-I" + str(production / "include"),
        str(production / "src/dm05_public_prefix_postnorm.cu"),
        str(wrapper),
        "-o",
        str(library),
    ]
    subprocess.run(command, check=True)
    lib = ctypes.CDLL(str(library))
    launch = lib.run
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    def enqueue(x, residual, weight, output):
        assert (
            launch(
                x.data_ptr(),
                residual.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                x.shape[0],
                stream.cuda_stream,
            )
            == 0
        )

    manifest = json.loads((args.bundle / "manifest.json").read_text())
    side_path = args.bundle / "runtime/weights.json"
    assert file_record(side_path) == manifest["files"]["runtime/weights.json"]
    side = json.loads(side_path.read_text())
    pack_path = args.bundle / "runtime/weights.dm05w"
    assert file_record(pack_path) == manifest["files"]["runtime/weights.dm05w"]
    model_path = args.checkpoint / "model.safetensors"
    source_model = file_record(model_path)
    assert (
        source_model["sha256"]
        == manifest["source"]["files"]["model.safetensors"]["sha256"]
        == side["source_model_sha256"]
    )
    records = {item["name"]: item for item in side["tensors"]}
    weights, weight_records = [], {}
    with (
        pack_path.open("rb") as pack,
        safe_open(str(model_path), framework="pt", device="cpu") as checkpoint,
    ):
        for layer in range(34):
            name = f"language.layers.{layer}.post_feedforward_norm.weight"
            item = records[name]
            assert item["dtype"] == "BF16" and item["shape"] == [2560] and item["bytes"] == 5120
            pack.seek(item["offset"])
            payload = pack.read(item["bytes"])
            assert hashlib.sha256(payload).hexdigest() == item["sha256"]
            value = checkpoint.get_tensor(item["sources"][0])
            assert value.dtype == torch.bfloat16 and tensor_bytes(value) == payload
            weights.append(value.cuda())
            weight_records[name] = item
    module = Gemma3RMSNorm(2560, eps=1e-6).cuda().bfloat16()

    def oracle(x, residual, weight):
        module.weight.copy_(weight)
        return module(x) + residual

    result = {
        "schema_version": 1,
        "kind": "public_prefix_postffn_gpu_regression",
        "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "bundle_manifest": file_record(args.bundle / "manifest.json"),
        "source_model": source_model,
        "verified_pack": file_record(pack_path),
        "norm_source_pack_identity": weight_records,
        "oracle_source": inspect.getsource(Gemma3RMSNorm),
        "production_source": {
            str(path.relative_to(source)): file_record(path)
            for path in (
                production / "src/dm05_public_prefix_postnorm.cu",
                production / "include/dm05_public_prefix_postnorm.h",
                production / "src/dm05_runtime.cpp",
                Path(__file__).resolve(),
            )
        },
        "build_command": command,
        "compiled_library": file_record(library),
        "cases": {},
        "bucket_regression": [],
        "scope": "same-input production operator regression; full-model parity/quality pending",
    }

    def read_native(directory, name, bucket):
        return (
            torch.frombuffer(
                bytearray((directory / (name + ".bf16")).read_bytes()), dtype=torch.bfloat16
            )
            .reshape(bucket, 2560)
            .cuda()
        )

    def graph_checks(x, residual, weight, output):
        enqueue(x, residual, weight, output)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            enqueue(x, residual, weight, output)
        checks = []
        for replay in range(3):
            if replay == 2:
                x.mul_(0.5)
                residual.mul_(0.5)
            expected = oracle(x, residual, weight)
            output.fill_(7)
            graph.replay()
            stream.synchronize()
            checks.append(exact(output, expected))
        return checks

    for name, length, bucket in [
        ("original880", 880, 896),
        ("full896", 896, 896),
        ("long907", 907, 1024),
    ]:
        case = args.parity / name
        native, reference = case / "native-dump", case / "reference/case-000/boundaries"
        assert (
            json.loads((case / "reference/reference.json").read_text())["bundle_sha256"]
            == result["bundle_manifest"]["sha256"]
        )
        metadata = json.loads((reference / "boundaries.json").read_text())["tensors"]

        def read_reference(stage):
            path = reference / (stage + ".bf16")
            recorded = metadata[stage]
            assert file_record(path) == {key: recorded[key] for key in ("sha256", "size_bytes")}
            return read_native(reference, stage, length)

        x = read_native(native, "prefix_layer_0_mlp_output", bucket)
        residual = read_native(native, "prefix_layer_0_post_attention_residual", bucket)
        exact(x[:length], read_reference("prefix_layer_0_mlp_output"))
        exact(residual[:length], read_reference("prefix_layer_0_post_attention_residual"))
        expected = oracle(x, residual, weights[0])
        exact(expected[:length], read_reference("prefix_layer_0_hidden_output"))
        output = torch.empty_like(x)
        enqueue(x, residual, weights[0], output)
        stream.synchronize()
        entry = {
            "length": length,
            "bucket": bucket,
            "direct_all_bucket_rows": exact(output, expected),
            "native_old_failure": compare(
                output[:length],
                read_native(native, "prefix_layer_0_hidden_output", bucket)[:length],
            ),
            "input_records": {
                str(path): file_record(path)
                for path in (
                    native / "prefix_layer_0_mlp_output.bf16",
                    native / "prefix_layer_0_post_attention_residual.bf16",
                    reference / "prefix_layer_0_hidden_output.bf16",
                )
            },
        }
        (args.out / (name + "-hidden.bf16")).write_bytes(tensor_bytes(output))
        entry["graph_replays_original_then_updated"] = graph_checks(x, residual, weights[0], output)
        result["cases"][name] = entry
        (args.out / "result-partial.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, "direct and Graph exact", flush=True)

    if args.fp8_bundle:
        fp8_manifest = json.loads((args.fp8_bundle / "manifest.json").read_text())
        assert fp8_manifest["source"]["model_sha256"] == manifest["source"]["model_sha256"]
        assert (
            fp8_manifest["source"]["files"]["model.safetensors"]["sha256"] == source_model["sha256"]
        )
        fp8_side_path = args.fp8_bundle / "runtime/weights.json"
        fp8_pack_path = args.fp8_bundle / "runtime/weights.dm05w"
        assert file_record(fp8_side_path) == fp8_manifest["files"]["runtime/weights.json"]
        assert file_record(fp8_pack_path) == fp8_manifest["files"]["runtime/weights.dm05w"]
        fp8_side = json.loads(fp8_side_path.read_text())
        assert fp8_side["source_model_sha256"] == source_model["sha256"]
        fp8_records = {item["name"]: item for item in fp8_side["tensors"]}
        # FP8 packs can omit the BF16 MLP projection matrices. Bind the norm
        # tensors themselves instead of requiring two different packs to match.
        with fp8_pack_path.open("rb") as pack:
            for name, item in weight_records.items():
                fp8_item = fp8_records[name]
                assert (
                    fp8_item["dtype"] == "BF16"
                    and fp8_item["shape"] == [2560]
                    and fp8_item["bytes"] == 5120
                )
                pack.seek(fp8_item["offset"])
                payload = pack.read(fp8_item["bytes"])
                assert hashlib.sha256(payload).hexdigest() == fp8_item["sha256"] == item["sha256"]
        assert (
            json.loads((args.fp8_actions).read_text())["bundle_sha256"]
            == file_record(args.fp8_bundle / "manifest.json")["sha256"]
        )
        x = read_native(args.fp8_dump, "prefix_layer_0_mlp_output", 896)
        residual = read_native(args.fp8_dump, "prefix_layer_0_post_attention_residual", 896)
        output = torch.empty_like(x)
        expected = oracle(x, residual, weights[0])
        enqueue(x, residual, weights[0], output)
        stream.synchronize()
        result["fp8_same_input"] = {
            "scope": "actual captured FP8 MLP output/residual injected into actual Torch norm and production norm; not end-to-end FP8/reference parity",
            "asset_manifest": file_record(args.fp8_bundle / "manifest.json"),
            "verified_pack": file_record(fp8_pack_path),
            "source_bound_norm_tensors_verified": 34,
            "action_record": file_record(args.fp8_actions),
            "inputs": {
                str(path): file_record(path)
                for path in (
                    args.fp8_dump / "prefix_layer_0_mlp_output.bf16",
                    args.fp8_dump / "prefix_layer_0_post_attention_residual.bf16",
                )
            },
            "direct": exact(output, expected),
            "graph_replays_original_then_updated": graph_checks(x, residual, weights[0], output),
        }
        (args.out / "result-partial.json").write_text(json.dumps(result, indent=2) + "\n")
        print("FP8 actual captured input direct and Graph exact", flush=True)

    for bucket in (576, 704, 768, 896, 1024):
        x = torch.randn((bucket, 2560), dtype=torch.bfloat16, device="cuda") * 8
        residual = torch.randn_like(x) * 16
        x[-4:] = 0
        residual[-4:] = 0
        storage = torch.full((x.numel() + 2,), -123, dtype=torch.bfloat16, device="cuda")
        output = storage[1:-1].reshape_as(x)
        active_weight = weights[0].clone()
        enqueue(x, residual, active_weight, output)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            enqueue(x, residual, active_weight, output)
        checks = []
        for layer, weight in enumerate(weights):
            active_weight.copy_(weight)
            expected = oracle(x, residual, active_weight)
            output.fill_(7)
            enqueue(x, residual, active_weight, output)
            stream.synchronize()
            direct = exact(output, expected)
            replay_checks = []
            for replay in range(3):
                if replay == 2:
                    x.copy_(torch.roll(x, 1, 0))
                    residual.copy_(torch.roll(residual, 2, 0))
                    expected = oracle(x, residual, active_weight)
                output.fill_(7)
                graph.replay()
                stream.synchronize()
                replay_checks.append(exact(output, expected))
                assert bool((storage[[0, -1]] == -123).all())
            checks.append({"layer": layer, "direct": direct, "graph_replays": replay_checks})
        result["bucket_regression"].append(
            {
                "bucket": bucket,
                "actual_weights": 34,
                "output_guards_unchanged": True,
                "checks": checks,
            }
        )
        (args.out / "result-partial.json").write_text(json.dumps(result, indent=2) + "\n")
        print("bucket", bucket, "all 34 actual weights direct/Graph exact", flush=True)

    x = torch.ones((576, 2560), dtype=torch.bfloat16, device="cuda")
    residual, weight, output = x.clone(), weights[0].clone(), torch.full_like(x, -123)
    pointers = [t.data_ptr() for t in (x, residual, weight, output)]
    invalid = []
    for index in range(4):
        bad = pointers.copy()
        bad[index] = 0
        invalid.append(("null_" + str(index), bad, 576))
    for rows in (0, 1, 7, 575, 577, 880, 907, 1025, 2**64 - 1):
        invalid.append(("rows_" + str(rows), pointers.copy(), rows))
    for index in range(3):
        for offset in (0, 2):
            bad = pointers.copy()
            bad[3] = bad[index] + offset
            invalid.append((f"output_overlap_{index}_{offset}", bad, 576))
    for index in range(4):
        bad = pointers.copy()
        bad[index] += 1
        invalid.append(("unaligned_" + str(index), bad, 576))
    snapshots = [t.clone() for t in (x, residual, weight, output)]
    for name, ptrs, rows in invalid:
        assert launch(*ptrs, rows, stream.cuda_stream) != 0, name
        stream.synchronize()
        for actual, before in zip((x, residual, weight, output), snapshots):
            exact(actual, before)
    result["invalid_calls_rejected_all_input_output_bytes_unchanged"] = [
        name for name, _, _ in invalid
    ]
    result["status"] = "passed_same_input_operator_only"
    result["completed_at_utc8"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
