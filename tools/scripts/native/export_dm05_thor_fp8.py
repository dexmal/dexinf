#!/usr/bin/env python3
"""Export the reference thorFP8 quantization into a native, immutable weight pack.

This is an offline build step. The native runtime never imports the reference
Python package, loads PyTorch, or quantizes weights during a request.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for data in iter(lambda: file.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def export(checkpoint, calibration, reference, output, chunk_size=None):
    # Process-local workaround for the optional Hub-kernels/Transformers mismatch.
    sys.modules.setdefault("kernels", None)
    import torch
    from safetensors import safe_open
    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding

    if torch.cuda.get_device_capability() != (11, 0):
        raise ValueError("thorFP8 export requires Thor SM110")
    if output.exists() or output.with_suffix(output.suffix + ".json").exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(reference.resolve()))
    from opendm.infer.dm05_prefix_mlp_fp4 import (
        _global_scale,
        _quantize_linear_weight,
        load_prefix_mlp_fp4_calibration,
    )
    from opendm.infer.dm05_w8a16 import quantize_per_output_channel

    ranges = load_prefix_mlp_fp4_calibration(
        calibration, expected_layer_count=34, expected_hidden_size=2560
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix=".thorFP8-", dir=output.parent) as temporary:
        packed_path = Path(temporary) / "weights.pack"
        with (
            packed_path.open("w+b") as packed,
            safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as tensors,
        ):
            packed.seek(16 << 20)  # bounded index reservation, filled after streaming tensors

            def save(name, value):
                value = value.detach().contiguous().cpu()
                if value.dtype == torch.bfloat16:
                    dtype = 1
                elif value.dtype == torch.float32:
                    dtype = 2
                elif value.element_size() == 1:
                    dtype = 3
                else:
                    raise ValueError(f"unsupported tensor dtype: {value.dtype}")
                shape = list(value.shape) or [1]
                raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
                offset = (packed.tell() + 255) // 256 * 256
                packed.seek(offset)
                packed.write(raw)
                records.append(
                    dict(
                        name=name,
                        dtype=dtype,
                        shape=shape,
                        offset=offset,
                        bytes=len(raw),
                        sha256=hashlib.sha256(raw).hexdigest(),
                    )
                )

            def get(name):
                return tensors.get_tensor(name).to(device="cuda", dtype=torch.bfloat16)

            def fp8(name, weight):
                values = weight.float().contiguous()
                scale = (values.abs().amax().reshape(1) / 448).clamp_min(1e-12)
                save(
                    name + ".weight",
                    (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn),
                )
                save(name + ".scale", scale)

            config = json.loads((checkpoint / "config.json").read_text())
            rotary = Gemma3RotaryEmbedding(
                Gemma3TextConfig(**config["vlm_config"]["text_config"]), device="cpu"
            ).cuda()
            chunk_size = chunk_size if chunk_size is not None else config.get("chunk_size", 10)
            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("chunk_size must be a positive integer")
            rope_length = 1024 + chunk_size
            positions = torch.arange(rope_length, device="cuda")[None]
            dummy = torch.empty(1, rope_length, 2560, dtype=torch.bfloat16, device="cuda")
            for kind in ("sliding", "full"):
                cos, sin = rotary(dummy, positions, layer_type=kind + "_attention")
                save(f"rope.{kind}.cos", cos.squeeze(0))
                save(f"rope.{kind}.sin", sin.squeeze(0))

            for layer in range(34):
                source = f"model.vlm.model.language_model.layers.{layer}"
                target = f"prefix.{layer}."
                fp8(
                    target + "qkv",
                    torch.cat(
                        [get(f"{source}.self_attn.{p}_proj.weight") for p in ("q", "k", "v")]
                    ),
                )
                fp8(
                    target + "o",
                    get(f"{source}.self_attn.o_proj.weight").to(torch.float16),
                )
                save(
                    target + "input_global",
                    _global_scale(ranges.input_amax[layer], device=torch.device("cuda")),
                )
                save(
                    target + "down_input_global",
                    _global_scale(ranges.down_input_amax[layer], device=torch.device("cuda")),
                )
                for name in ("gate", "up", "down"):
                    weight = _quantize_linear_weight(get(f"{source}.mlp.{name}_proj.weight"))
                    save(target + name + ".weight", weight.matrix.t().view(torch.uint8))
                    save(target + name + ".scale", weight.block_scale)
                    save(target + name + ".global", weight.global_scale)
                source = f"model.action_expert.layers.{layer}"
                target = f"suffix.{layer}."
                matrices = {
                    "qkv": torch.cat(
                        [get(f"{source}.self_attn.{p}_proj.weight") for p in ("q", "k", "v")]
                    ),
                    "o": get(f"{source}.self_attn.o_proj.weight"),
                    "gate_up": torch.cat(
                        [get(f"{source}.mlp.{p}_proj.weight") for p in ("gate", "up")]
                    ),
                    "down": get(f"{source}.mlp.down_proj.weight"),
                }
                for name, value in matrices.items():
                    weight, scale = quantize_per_output_channel(value)
                    save(target + name + ".weight", weight)
                    save(target + name + ".scale", scale)
                print(f"exported layer {layer + 1}/34", flush=True)
            index = bytearray()
            for record in records:
                name = record["name"].encode()
                entry = struct.pack(
                    "<HBBIQQ",
                    len(name),
                    record["dtype"],
                    len(record["shape"]),
                    0,
                    record["offset"],
                    record["bytes"],
                )
                entry += struct.pack("<" + "Q" * len(record["shape"]), *record["shape"]) + name
                index.extend(entry + bytes((-len(entry)) % 8))
            if 24 + len(index) > 16 << 20:
                raise ValueError("weight index exceeds its reserved capacity")
            packed.seek(0)
            packed.write(struct.pack("<8sIIQ", b"DM05WGT\0", 2, len(records), len(index)))
            packed.write(index)
            packed.flush()
            os.fsync(packed.fileno())
        metadata = {
            "format": "dm05_thor_fp8",
            "version": 1,
            "weight_profile_id": "dm05-thor-quantized-weights-v1",
            "cuda_capability": [11, 0],
            "suffix_length": chunk_size,
            "source_model_sha256": sha256(checkpoint / "model.safetensors"),
            "source_config_sha256": sha256(checkpoint / "config.json"),
            "calibration_sha256": sha256(calibration),
            "pack_sha256": sha256(packed_path),
            "pack_bytes": packed_path.stat().st_size,
            "reference_sources": {
                name: sha256(reference / "opendm/infer" / name)
                for name in (
                    "dm05_prefix_mlp_fp4.py",
                    "dm05_prefix_projection.py",
                    "dm05_w8a16.py",
                    "dm05_bigkernel.py",
                )
            },
            "tensors": records,
        }
        os.link(packed_path, output)  # fail if another process created the destination
        with output.with_suffix(output.suffix + ".json").open("x") as file:
            json.dump(metadata, file, indent=2)
            file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, help="Effective model chunk size")
    args = parser.parse_args()
    export(args.checkpoint, args.calibration, args.reference, args.out, args.chunk_size)


if __name__ == "__main__":
    main()
