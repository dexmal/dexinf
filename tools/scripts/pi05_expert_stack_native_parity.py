"""Replay the 18-layer PI0.5 suffix stack with the isolated native stages.

The prefix KV and suffix input come from a source-bound official PyTorch
fixture. This is a diagnostic replay, not a native end-to-end policy runtime.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.models.pi05.building.verify_conversion import verify_conversion
from dexinf.artifacts import hash_file as sha256


from dexinf.models.pi05.building.native_stage import U16, F32, I32, Stage, bits

BASE = "paligemma_with_expert.gemma_expert.model"


def statistics(observed: np.ndarray, expected: np.ndarray) -> dict:
    if observed.shape != expected.shape:
        raise ValueError(f"shape differs: {observed.shape} != {expected.shape}")
    # BF16 is not NumPy float16: shift the bits into float32 for value errors.
    observed_f = (observed.astype(np.uint32) << 16).view(np.float32)
    expected_f = (expected.astype(np.uint32) << 16).view(np.float32)
    error = np.abs(observed_f.astype(np.float64) - expected_f.astype(np.float64))
    return {
        "unequal_bf16": int(np.count_nonzero(observed != expected)),
        "total_bf16": int(expected.size),
        "max_abs": float(error.max()),
        "mean_abs": float(error.mean()),
    }


def run(
    raw: Path,
    converted: Path,
    openpi: Path,
    fixture: Path,
    fixture_report: Path,
    library_dir: Path,
    out: Path,
    *,
    device: str,
    input_mode: str = "native",
    trace_out: Path | None = None,
    trajectory_fixture: Path | None = None,
    trajectory_report: Path | None = None,
    trajectory_step: int | None = None,
) -> dict:
    import torch
    from safetensors import safe_open

    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("PI0.5 native expert stack replay requires CUDA")
    native_device = int(device.split(":", 1)[1])
    if input_mode not in ("native", "official"):
        raise ValueError("input_mode must be native or official")
    conversion = verify_conversion(raw, converted, openpi)
    prior = json.loads(fixture_report.read_text())
    if (
        prior.get("scope") != "pi05-expert-stack-official-pytorch-fixture-only"
        or prior.get("captured_expert_layers") != 18
        or prior.get("trace_sha256") != sha256(fixture)
        or prior.get("hooks_preserve_first_velocity") is not True
        or prior.get("effective_weight_sha256")
        != conversion["inference_weight_identity"]["effective_weight_sha256"]
    ):
        raise ValueError("Official stack fixture identity differs")
    with np.load(fixture, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if (
        len([key for key in arrays if re.fullmatch(r"expert_layer[0-9]{2}_output_bf16_bits", key)])
        != 18
    ):
        raise ValueError("Expected 18 official expert outputs")
    required = {
        "suffix_embeddings": ((1, 10, 1024), np.float32),
        "condition": ((1, 1024), np.float32),
        "suffix_positions": ((1, 10), np.int64),
        "layer0_attention_mask": ((1, 1, 10, 978), np.float32),
        "layer0_rope_cos_bf16_bits": ((1, 10, 256), np.uint16),
        "layer0_rope_sin_bf16_bits": ((1, 10, 256), np.uint16),
    }
    for layer_index in range(18):
        stem = f"expert_layer{layer_index:02d}"
        required[f"{stem}_prefix_key_bf16_bits"] = ((1, 1, 968, 256), np.uint16)
        required[f"{stem}_prefix_value_bf16_bits"] = ((1, 1, 968, 256), np.uint16)
        required[f"{stem}_output_bf16_bits"] = ((1, 10, 1024), np.uint16)
    for name, (shape, dtype) in required.items():
        if name not in arrays or arrays[name].shape != shape or arrays[name].dtype != dtype:
            raise ValueError(f"Official fixture tensor shape/dtype differs: {name}")
    trajectory_meta = None
    if trajectory_step is not None:
        if (
            trajectory_fixture is None
            or trajectory_report is None
            or input_mode != "native"
            or not 0 <= trajectory_step < 10
        ):
            raise ValueError("Trajectory replay requires a named native step and artifacts")
        trajectory_meta = json.loads(trajectory_report.read_text())
        if (
            trajectory_meta.get("scope")
            != "pi05-official-pytorch-ten-step-fixed-observation-trajectory"
            or trajectory_meta.get("trace_sha256") != sha256(trajectory_fixture)
            or trajectory_meta.get("expert_fixture_report_sha256") != sha256(fixture_report)
            or trajectory_meta.get("expert_fixture_trace_sha256") != sha256(fixture)
            or trajectory_meta.get("effective_weight_sha256")
            != conversion["inference_weight_identity"]["effective_weight_sha256"]
            or trajectory_meta.get("steps") != 10
            or trajectory_meta.get("manual_euler_matches_sample_actions") is not True
        ):
            raise ValueError("PI0.5 trajectory artifact identity differs")
        with np.load(trajectory_fixture, allow_pickle=False) as archive:
            suffix = archive[f"step{trajectory_step:02d}_suffix"].copy()
            condition_override = archive[f"step{trajectory_step:02d}_condition"].copy()
        if (
            suffix.shape != (1, 10, 1024)
            or suffix.dtype != np.float32
            or condition_override.shape != (1, 1024)
            or condition_override.dtype != np.float32
        ):
            raise ValueError("PI0.5 trajectory suffix/condition shape differs")
        if trajectory_step == 0 and (
            not np.array_equal(suffix, arrays["suffix_embeddings"])
            or not np.array_equal(condition_override, arrays["condition"])
        ):
            raise ValueError("PI0.5 first trajectory input differs from expert fixture")
        arrays["suffix_embeddings"] = suffix
        arrays["condition"] = condition_override
    elif trajectory_fixture is not None or trajectory_report is not None:
        raise ValueError("Trajectory paths require --trajectory-step")
    required_libraries = {
        "adarms": "libpi05-adarms-explicit.so",
        "expert_qkv": "libpi05-expert-qkv.so",
        "expert_rope": "libpi05-expert-rope.so",
        "expert_attention": "libpi05-expert-attention.so",
        "expert_attention_output": "libpi05-expert-attention-output.so",
        "expert_mlp": "libpi05-expert-mlp.so",
    }
    libraries = {key: library_dir / name for key, name in required_libraries.items()}
    library_hashes = {key: sha256(path) for key, path in libraries.items()}
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    table_rows = 1024
    positions = np.ascontiguousarray(arrays["suffix_positions"].reshape(10), dtype=np.int32)
    if int(positions.min()) < 0 or int(positions.max()) >= table_rows:
        raise ValueError("Position beyond rotary table")
    # Only positions used by this fixed fixture are populated. This deliberately
    # uses the official model's observed rotary values and is not a general RoPE
    # implementation or proof that a generated table matches the policy.
    cosine = np.zeros((1, table_rows, 256), dtype=np.uint16)
    sine = np.zeros_like(cosine)
    cosine[:, positions] = arrays["layer0_rope_cos_bf16_bits"]
    sine[:, positions] = arrays["layer0_rope_sin_bf16_bits"]
    active = []

    def stage(name, create_types, run_types, *args):
        result = Stage(libraries[name], name, create_types, run_types, native_device, *args)
        active.append(result)
        return result

    def bf16_weight(reader, name, shape):
        weight = reader.get_tensor(name)
        if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
            raise ValueError(f"Converted expert tensor differs: {name}")
        return bits(weight)

    def adarms_weight(reader, name):
        weight = reader.get_tensor(f"{name}.weight").float()
        bias = reader.get_tensor(f"{name}.bias").float()
        if tuple(weight.shape) != (3072, 1024) or tuple(bias.shape) != (3072,):
            raise ValueError(f"Converted AdaRMS tensor differs: {name}")
        return np.ascontiguousarray(weight.numpy()), np.ascontiguousarray(bias.numpy())

    def norm(module, residual, condition):
        modulation = np.empty(3072, np.float32)
        normalized = np.empty((1, 10, 1024), np.uint16)
        gate = np.empty((1, 1, 1024), np.uint16)
        module.run(residual, condition, modulation, normalized, gate)
        return normalized, gate

    suffix = torch.from_numpy(arrays["suffix_embeddings"].copy()).to(device)
    x = bits(suffix.to(torch.bfloat16))
    condition = np.ascontiguousarray(arrays["condition"], dtype=np.float32)
    mask = np.ascontiguousarray(arrays["layer0_attention_mask"].reshape(10, 978), dtype=np.float32)
    checks = []
    last_layer_output = None
    try:
        rope = stage(
            "expert_rope",
            [ctypes.c_int, U16, U16],
            [U16, U16, I32, U16, U16],
            table_rows,
            cosine,
            sine,
        )
        with safe_open(converted / "model.safetensors", framework="pt", device="cpu") as reader:
            for layer_index in range(18):
                base = f"{BASE}.layers.{layer_index}"
                input_weight, input_bias = adarms_weight(reader, f"{base}.input_layernorm.dense")
                post_weight, post_bias = adarms_weight(
                    reader, f"{base}.post_attention_layernorm.dense"
                )
                input_norm = stage(
                    "adarms",
                    [F32, F32, ctypes.c_float],
                    [U16, F32, F32, U16, U16],
                    input_weight,
                    input_bias,
                    np.float32(1e-6),
                )
                post_norm = stage(
                    "adarms",
                    [F32, F32, ctypes.c_float],
                    [U16, F32, F32, U16, U16],
                    post_weight,
                    post_bias,
                    np.float32(1e-6),
                )
                qkv = stage(
                    "expert_qkv",
                    [U16, U16, U16],
                    [U16, U16, U16, U16],
                    *[
                        bf16_weight(reader, f"{base}.self_attn.{name}_proj.weight", (width, 1024))
                        for name, width in (("q", 2048), ("k", 256), ("v", 256))
                    ],
                )
                attention = stage(
                    "expert_attention",
                    [U16, U16, F32],
                    [U16, U16, U16, U16],
                    arrays[f"expert_layer{layer_index:02d}_prefix_key_bf16_bits"],
                    arrays[f"expert_layer{layer_index:02d}_prefix_value_bf16_bits"],
                    mask,
                )
                output = stage(
                    "expert_attention_output",
                    [U16],
                    [U16, U16, U16, U16, U16],
                    bf16_weight(reader, f"{base}.self_attn.o_proj.weight", (1024, 2048)),
                )
                mlp = stage(
                    "expert_mlp",
                    [U16, U16, U16],
                    [U16, U16, U16, U16, U16],
                    bf16_weight(reader, f"{base}.mlp.gate_proj.weight", (4096, 1024)),
                    bf16_weight(reader, f"{base}.mlp.up_proj.weight", (4096, 1024)),
                    bf16_weight(reader, f"{base}.mlp.down_proj.weight", (1024, 4096)),
                )
                normalized, input_gate = norm(input_norm, x, condition)
                q = np.empty((1, 10, 2048), np.uint16)
                k = np.empty((1, 10, 256), np.uint16)
                v = np.empty((1, 10, 256), np.uint16)
                qkv.run(normalized, q, k, v)
                rotated_q = np.empty_like(q)
                rotated_k = np.empty_like(k)
                rope.run(q, k, positions, rotated_q, rotated_k)
                context = np.empty_like(q)
                attention.run(rotated_q, rotated_k, v, context)
                projected = np.empty((1, 10, 1024), np.uint16)
                after_attention = np.empty_like(projected)
                output.run(context, x, input_gate, projected, after_attention)
                post_normalized, post_gate = norm(post_norm, after_attention, condition)
                mlp_output = np.empty_like(projected)
                layer_output = np.empty_like(projected)
                mlp.run(post_normalized, after_attention, post_gate, mlp_output, layer_output)
                expected = arrays[f"expert_layer{layer_index:02d}_output_bf16_bits"]
                row = {"layer": layer_index}
                if trajectory_meta is None:
                    row["native_vs_official"] = statistics(layer_output, expected)
                if trajectory_meta is None and layer_index in (0, 3, 9, 16):
                    stem = "layer0_" if layer_index == 0 else f"expert_layer{layer_index:02d}_"
                    observed = {
                        "normalized": normalized,
                        "input_gate": input_gate,
                        "q_raw": q,
                        "k_raw": k,
                        "v_raw": v,
                        "attention_context": context,
                        "attention_output": projected,
                        "after_attention": after_attention,
                        "post_normalized": post_normalized,
                        "post_gate": post_gate,
                        "mlp": mlp_output,
                    }
                    fixture_names = {
                        "normalized": "normalized",
                        "input_gate": "input_gate",
                        "q_raw": "query_raw",
                        "k_raw": "key_raw",
                        "v_raw": "value_raw",
                    }
                    if layer_index != 0:
                        fixture_names.update(q_raw="q_raw", k_raw="k_raw", v_raw="v_raw")
                    row["boundaries"] = {
                        name: statistics(
                            value, arrays[f"{stem}{fixture_names.get(name, name)}_bf16_bits"]
                        )
                        for name, value in observed.items()
                    }
                checks.append(row)
                last_layer_output = layer_output.copy()
                x = layer_output if input_mode == "native" else expected.copy()
                for module in (input_norm, post_norm, qkv, attention, output, mlp):
                    module.close()
    finally:
        for module in reversed(active):
            module.close()
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": (
            "pi05-native-expert-suffix-18-layer-diagnostic-replay"
            if trajectory_meta is None
            else "pi05-native-expert-suffix-teacher-forced-step-diagnostic"
        ),
        "input_mode": input_mode,
        "source_model_sha256": conversion["source_model_sha256"],
        "effective_weight_sha256": conversion["inference_weight_identity"][
            "effective_weight_sha256"
        ],
        "fixture_report_sha256": sha256(fixture_report),
        "fixture_trace_sha256": sha256(fixture),
        "library_sha256": library_hashes,
        "script_sha256": sha256(Path(__file__).resolve()),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(native_device),
        "layers": checks,
        "final_layer_max_abs": (
            checks[-1]["native_vs_official"]["max_abs"] if trajectory_meta is None else None
        ),
    }
    if trajectory_meta is not None:
        result["trajectory_report_sha256"] = sha256(trajectory_report)
        result["trajectory_trace_sha256"] = sha256(trajectory_fixture)
        result["trajectory_step"] = trajectory_step
    if trace_out is not None:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace_out, final_layer_bf16_bits=last_layer_output)
        result["trace_sha256"] = sha256(trace_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-report", type=Path, required=True)
    parser.add_argument("--library-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-mode", choices=("native", "official"), default="native")
    parser.add_argument("--trace-out", type=Path)
    parser.add_argument("--trajectory-fixture", type=Path)
    parser.add_argument("--trajectory-report", type=Path)
    parser.add_argument("--trajectory-step", type=int)
    args = parser.parse_args()
    report = run(
        args.raw,
        args.converted,
        args.openpi,
        args.fixture,
        args.fixture_report,
        args.library_dir,
        args.out,
        device=args.device,
        input_mode=args.input_mode,
        trace_out=args.trace_out,
        trajectory_fixture=args.trajectory_fixture,
        trajectory_report=args.trajectory_report,
        trajectory_step=args.trajectory_step,
    )
    print(
        json.dumps(
            {
                "layers": len(report["layers"]),
                "last": report["layers"][-1].get("native_vs_official"),
                "trajectory_step": report.get("trajectory_step"),
            }
        )
    )
