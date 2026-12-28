#!/usr/bin/env python3
"""Inject actual native prefix prenorm into isolated Torch QKV operations."""

import argparse
import hashlib
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dexinf.artifacts import file_record, read_json, utc8_now, write_json  # noqa: E402
from tools.scripts.compare_snapflow_reference import error_stats, read_bf16  # noqa: E402
from tools.scripts.export_opendm_reference import export_tensor  # noqa: E402


def run(args):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from safetensors import safe_open

    if args.out.exists():
        raise ValueError("Refusing to overwrite a QKV injection")
    args.out.mkdir(parents=True)
    reference = args.reference / "case-000"
    manifest = read_json(reference / "boundaries/boundaries.json")
    prefix_length = read_json(reference / "case.json")["prefix_len"]
    bucket = read_json(reference / "case.json")["native_bucket"]
    if (prefix_length, bucket) != (880, 896):
        raise ValueError("This bounded diagnosis expects the recorded 880-token/b896 request")

    def tensor(path, shape):
        bits, _ = read_bf16(path, shape)
        return torch.from_numpy(bits.copy()).view(torch.bfloat16)

    inputs_path = args.native_dump / "prefix_layer_0_prenorm.bf16"
    inputs = tensor(inputs_path, (bucket, 2560))
    reference_inputs = tensor(
        reference / "boundaries/prefix_layer_0_prenorm.bf16", (1, prefix_length, 2560)
    )
    if not torch.equal(
        inputs[:prefix_length].view(torch.int16), reference_inputs[0].view(torch.int16)
    ):
        raise ValueError("The two prenorm inputs differ; this is not a same-input injection")
    reference_qkv = tensor(
        reference / "boundaries/prefix_layer_0_qkv.bf16", (1, prefix_length, 4096)
    )[0]
    native_qkv = tensor(args.native_dump / "prefix_layer_0_qkv.bf16", (bucket, 4096))[
        :prefix_length
    ]
    weights = []
    source_records = {}
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as stream:
        for letter in "qkv":
            name = f"model.vlm.model.language_model.layers.0.self_attn.{letter}_proj.weight"
            weight = stream.get_tensor(name)
            if weight.dtype != torch.bfloat16:
                raise ValueError("Source projection weights must be BF16")
            source_records[name] = {
                "shape": list(weight.shape),
                "sha256": hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest(),
            }
            weights.append(weight)
    concatenated = torch.cat(weights, dim=0)
    sidecar = read_json(args.bundle / "runtime/weights.json")
    packed_record = next(
        record
        for record in sidecar["tensors"]
        if record["name"] == "language.layers.0.attn.qkv.weight"
    )
    with (args.bundle / "runtime/weights.dm05w").open("rb") as stream:
        stream.seek(packed_record["offset"])
        payload = stream.read(packed_record["bytes"])
    if hashlib.sha256(payload).hexdigest() != packed_record["sha256"]:
        raise ValueError("Actual packed QKV bytes differ from the recorded tensor hash")
    packed = (
        torch.from_numpy(np.frombuffer(payload, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(2560, 4096)
    )
    if not torch.equal(packed.view(torch.int16), concatenated.T.contiguous().view(torch.int16)):
        raise ValueError("Packed QKV weight is not an exact transpose of actual source Q/K/V")
    export_tensor(args.out / "native_prenorm.bf16", inputs)
    export_tensor(args.out / "weight_transposed.bf16", packed)
    source = read_json(args.reference / "reference.json")
    current = inputs.to(args.device)
    gpu_weights = [weight.to(args.device) for weight in weights]
    merged = concatenated.to(args.device)
    gpu_packed = packed.to(args.device)
    results = {}

    def stats(actual, expected):
        return {
            **error_stats(actual.float().numpy(), expected.float().numpy()),
            "bf16_bit_mismatches": int(
                torch.count_nonzero(actual.view(torch.int16) != expected.view(torch.int16))
            ),
        }

    def record(name, value):
        actual = value.detach().cpu()[:prefix_length].contiguous()
        results[name] = {
            "vs_reference": stats(actual, reference_qkv),
            "vs_native": stats(actual, native_qkv),
            "output": export_tensor(args.out / (name + ".bf16"), value),
        }

    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        with torch.inference_mode():
            record(
                "separate_bf16",
                torch.cat(
                    [functional.linear(current[:prefix_length], weight) for weight in gpu_weights],
                    dim=-1,
                ),
            )
            record("concat_bf16", functional.linear(current[:prefix_length], merged))
            record(
                "padded_separate_bf16",
                torch.cat(
                    [functional.linear(current, weight) for weight in gpu_weights],
                    dim=-1,
                ),
            )
            record("padded_concat_bf16", functional.linear(current, merged))
            record("padded_packed_matmul_bf16", current @ gpu_packed)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            record(
                "no_reduced_separate_bf16",
                torch.cat(
                    [functional.linear(current[:prefix_length], weight) for weight in gpu_weights],
                    dim=-1,
                ),
            )
            record("no_reduced_padded_concat_bf16", functional.linear(current, merged))
            torch.backends.cuda.matmul.allow_tf32 = False
            record(
                "fp32_then_bf16",
                functional.linear(current.float(), merged.float()).to(torch.bfloat16),
            )
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
        torch.backends.cuda.matmul.allow_tf32 = tf32
    observed_actions = np.load(reference / "normalized_actions.npy", allow_pickle=False)
    original_actions = np.load(
        args.original_reference / "case-000/normalized_actions.npy", allow_pickle=False
    )
    result = {
        "schema_version": 1,
        "kind": "prefix_qkv_same_input_gpu_injection",
        "created_at_utc8": utc8_now(),
        "bundle_sha256": source["bundle_sha256"],
        "source_model_sha256": source["source"]["model_sha256"],
        "native_prenorm_matches_reference_bits": True,
        "packed_weight_matches_actual_source_bits": True,
        "packed_tensor": packed_record,
        "source_tensors": source_records,
        "reference_boundaries": file_record(reference / "boundaries/boundaries.json"),
        "reference_qkv": manifest["tensors"]["prefix_layer_0_qkv"],
        "native_prenorm": file_record(inputs_path),
        "native_qkv": file_record(args.native_dump / "prefix_layer_0_qkv.bf16"),
        "observer_normalized_actions_vs_original_reference": error_stats(
            observed_actions, original_actions
        ),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(args.device),
        "original_torch_flags": {
            "allow_bf16_reduced_precision_reduction": reduced,
            "allow_tf32": tf32,
        },
        "variants": results,
        "scope": "Isolated GPU Torch projection of actual same native prenorm and verified source/pack weights; no runtime modification or parity PASS",
        "script": file_record(Path(__file__)),
    }
    write_json(args.out / "result.json", result)
    for name, item in results.items():
        print(
            name,
            "reference",
            item["vs_reference"]["max_abs"],
            item["vs_reference"]["bf16_bit_mismatches"],
            "native",
            item["vs_native"]["max_abs"],
            item["vs_native"]["bf16_bit_mismatches"],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "model",
        "bundle",
        "reference",
        "original-reference",
        "native-dump",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
