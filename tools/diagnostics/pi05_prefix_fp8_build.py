"""Build a calibrated PI05 Prefix MLP FP8 candidate from native boundaries.

Adapted from OpenDM's explicit E4M3 Q/DQ recipe at
8798d7e1d521b2d8571a5e64609c0bed17e5a94b. PI05 uses 17 executed MLPs,
2048/16384 dimensions and BF16 boundaries; DM05 engines/scales are incompatible.
This diagnostic does not publish or accept a model bundle.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import numpy as np


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_range(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("FP8 calibration range must be finite and nonnegative")
    return max(value / 448.0, 1e-8)


def contracts(calibration_path, validation_path, weights):
    calibration, validation = [
        json.loads(p.read_text()) for p in (calibration_path, validation_path)
    ]
    source_sha = digest(weights)
    for role, report, count in (("calibration", calibration, 120), ("validation", validation, 40)):
        expected_scopes = {
            f"pi05-prefix-fp8-native-{role}-ranges",
            f"pi05-prefix-fp8-imported-{role}-ranges",
        }
        if (
            report.get("format_version") != 2
            or report.get("role") != role
            or report.get("scope") not in expected_scopes
            or report["assets"]["weights_sha256"] != source_sha
            or report["cohort"]["sample_count"] != count
            or report["cohort"]["disjoint_from_parity_replay_and_other_split"] is not True
            or report["geometry"]["prefix_tokens"] not in (544, 712, 968)
            or report["geometry"]["hidden_size"] != 2048
            or report["geometry"]["intermediate_size"] != 16384
            or report["geometry"]["boundary_dtype"] != "bfloat16"
            or report["geometry"]["executed_mlp_layers"] != 17
            or set(report["layers"]) != {str(i) for i in range(17)}
        ):
            raise ValueError(f"Native {role} contract differs")
        if report["scope"].startswith("pi05-prefix-fp8-imported-"):
            imported = report.get("imported_scale_source", {})
            payload = {
                key: report[key] for key in ("activation", "cohort", "geometry", "layers", "noise")
            }
            payload_sha = sha256(
                json.dumps(
                    payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode()
            ).hexdigest()
            if (
                imported.get("scope") != f"pi05-prefix-fp8-native-{role}-ranges"
                or imported.get("range_payload_sha256") != payload_sha
                or imported.get("fresh_calibration_claim") is not False
                or imported.get("ranges_unchanged") is not True
            ):
                raise ValueError(f"Imported {role} scale provenance differs")
        ids = report["cohort"]["semantic_sha256"]
        if len(set(ids)) != count or any(len(v) != 64 for v in ids):
            raise ValueError(f"Incomplete semantic identities for {role}")
        for layer in report["layers"].values():
            for boundary, width in (
                ("mlp_input", 2048),
                ("down_input", 16384),
                ("mlp_output", 2048),
            ):
                r = layer[boundary]
                rows = report["geometry"]["prefix_tokens"] * count
                if r["rows"] != rows or r["elements"] != rows * width:
                    raise ValueError("Incomplete activation range coverage")
                check_range(r["max_abs"])
    if (
        calibration["geometry"] != validation["geometry"]
        or calibration["assets"] != validation["assets"]
        or set(calibration["cohort"]["semantic_sha256"])
        & set(validation["cohort"]["semantic_sha256"])
    ):
        raise ValueError("Calibration/validation runtime or disjointness differs")
    return calibration, validation


def build_layer(trt, weights, rows, input_amax, down_amax, workspace_gib):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    value = network.add_input("hidden_states", trt.bfloat16, (1, rows, 2048))
    keepalive = []

    def qdq(tensor, amax, name):
        scale = np.asarray([check_range(amax)], dtype=np.float32)
        keepalive.append(scale)
        scale_tensor = network.add_constant(scale.shape, scale).get_output(0)
        q = network.add_quantize(tensor, scale_tensor, trt.fp8)
        q.name = name + ".quantize_e4m3"
        dq = network.add_dequantize(q.get_output(0), scale_tensor, trt.bfloat16)
        dq.name = name + ".dequantize_bf16"
        return dq.get_output(0)

    def constant(weight, name):
        # FP32 represents every source BF16 value exactly. The explicit cast
        # restores its type before Q/DQ; no FP16 range/rounding conversion.
        array = weight.float().transpose(0, 1).contiguous().numpy()[None]
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite source weight")
        keepalive.append(array)
        layer = network.add_constant(array.shape, array)
        layer.name = name + ".source_exact_fp32"
        cast = network.add_cast(layer.get_output(0), trt.bfloat16)
        cast.name = name + ".source_bf16"
        return qdq(cast.get_output(0), float(np.abs(array).max()), name)

    source = qdq(value, input_amax, "mlp_input")
    projected = []
    for name in ("gate_proj", "up_proj"):
        weight = constant(weights[name], name)
        layer = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.NONE
        )
        layer.name = name
        projected.append(layer.get_output(0))
    activated = network.add_activation(projected[0], trt.ActivationType.GELU_TANH)
    activated.name = "gelu_tanh_bf16"
    mixed = network.add_elementwise(
        activated.get_output(0), projected[1], trt.ElementWiseOperation.PROD
    )
    mixed.name = "gate_up_product_bf16"
    down_input = qdq(mixed.get_output(0), down_amax, "down_input")
    down = network.add_matrix_multiply(
        down_input,
        trt.MatrixOperation.NONE,
        constant(weights["down_proj"], "down_proj"),
        trt.MatrixOperation.NONE,
    )
    down.name = "down_proj"
    output = down.get_output(0)
    output.name = "layer_out"
    network.mark_output(output)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("PI05 FP8 BF16-boundary engine build failed")
    return bytes(serialized)


def probe_engine(torch, trt, path, capture, rows, warmups, samples):
    from tools.diagnostics.pi05_vision_trt_probe import TrtRunner, latency

    with np.load(capture, allow_pickle=False) as data:
        raw_input, raw_output = data["mlp_input"].copy(), data["mlp_output"].copy()
    if raw_input.size != rows * 2048 or raw_output.size != rows * 2048:
        raise ValueError("Validation capture geometry differs")
    x = torch.from_numpy(raw_input.reshape(1, rows, 2048)).view(torch.bfloat16).cuda()
    expected = torch.from_numpy(raw_output.reshape(1, rows, 2048)).view(torch.bfloat16).cuda()
    runner = TrtRunner(torch, trt, path)
    with torch.inference_mode():
        actual = runner(x)
        torch.cuda.synchronize()
        if actual.dtype != torch.bfloat16 or not torch.isfinite(actual).all():
            raise ValueError("FP8 output is nonfinite or has wrong dtype")
        delta = actual.float() - expected.float()
        errors = {
            "max_abs": float(delta.abs().max()),
            "mean_abs": float(delta.abs().mean()),
            "rmse": float(delta.square().mean().sqrt()),
            "bf16_mismatches": int((actual != expected).sum()),
        }
        times = latency(torch, lambda: runner(x), warmups, samples)
    inspector = runner.engine.create_engine_inspector()
    inspection = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    return {
        "errors_vs_native_bf16": errors,
        "latency": times,
        "single_heldout_boundary_only": True,
    }, inspection


def inspect_engine(torch, trt, path, rows):
    from tools.diagnostics.pi05_vision_trt_probe import TrtRunner

    runner = TrtRunner(torch, trt, path)
    identity = runner.identity()
    expected = [("hidden_states", "TensorIOMode.INPUT"), ("layer_out", "TensorIOMode.OUTPUT")]
    if any(
        not any(
            row["name"] == name
            and row["mode"] == mode
            and row["shape"] == [1, rows, 2048]
            and row["dtype"] == "DataType.BF16"
            for row in identity["io"]
        )
        for name, mode in expected
    ):
        raise ValueError("Built FP8 engine boundary differs")
    text = runner.engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    layers = json.loads(text)["Layers"]
    tactics = [row.get("TacticName", "") for row in layers if row.get("LayerType") == "gemm"]
    if len(tactics) != 3 or not all("e4m3" in name.lower() for name in tactics):
        raise ValueError("Engine does not expose all three expected FP8 GEMMs")
    return {"io": identity["io"], "fp8_gemm_tactics": tactics}, text


def main(args):
    import torch
    import tensorrt as trt
    from safetensors import safe_open

    if args.out.exists():
        raise FileExistsError(args.out)
    if not math.isfinite(args.workspace_gib) or args.workspace_gib <= 0:
        raise ValueError("Workspace must be finite and positive")
    calibration, validation = contracts(args.calibration, args.validation, args.weights)
    rows = calibration["geometry"]["prefix_tokens"]
    args.out.mkdir(parents=True)
    records = {}
    with safe_open(str(args.weights), framework="pt", device="cpu") as source:
        for index in args.layers:
            base = f"paligemma_with_expert.paligemma.model.language_model.layers.{index}.mlp."
            weights = {
                name: source.get_tensor(base + name + ".weight")
                for name in ("gate_proj", "up_proj", "down_proj")
            }
            for name, tensor in weights.items():
                expected = (2048, 16384) if name == "down_proj" else (16384, 2048)
                if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != expected:
                    raise ValueError("PI05 MLP source structure differs")
            ranges = calibration["layers"][str(index)]
            engine = args.out / f"layer_{index:02}.engine"
            engine.write_bytes(
                build_layer(
                    trt,
                    weights,
                    rows,
                    ranges["mlp_input"]["max_abs"],
                    ranges["down_input"]["max_abs"],
                    args.workspace_gib,
                )
            )
            record = {
                "file": engine.name,
                "sha256": digest(engine),
                "bytes": engine.stat().st_size,
                "input_amax": ranges["mlp_input"]["max_abs"],
                "down_amax": ranges["down_input"]["max_abs"],
                "heldout_peak_over_calibration": {
                    name: (
                        validation["layers"][str(index)][name]["max_abs"]
                        / max(ranges[name]["max_abs"], 448e-8)
                    )
                    for name in ("mlp_input", "down_input")
                },
                "peak_ratio_is_not_element_clipping_rate": True,
            }
            record["engine_inspection"], inspector = inspect_engine(torch, trt, engine, rows)
            inspector_path = args.out / f"layer_{index:02}.inspector.json"
            inspector_path.write_text(inspector)
            record["inspector_sha256"] = digest(inspector_path)
            if index == validation["validation_capture"]["layer"]:
                capture = args.validation.parent / validation["validation_capture"]["file"]
                if digest(capture) != validation["validation_capture"]["sha256"]:
                    raise ValueError("Heldout native capture hash differs")
                record["validation"], inspector = probe_engine(
                    torch, trt, engine, capture, rows, args.warmups, args.samples
                )
            records[str(index)] = record
            (args.out / "progress.json").write_text(json.dumps(records, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "layer": index,
                        "bytes": record["bytes"],
                        "validation": record.get("validation"),
                    }
                ),
                flush=True,
            )
    report = {
        "scope": "pi05-prefix-fp8-bf16-boundary-candidate",
        "status": "complete",
        "timestamp_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "geometry": calibration["geometry"],
        "quality_claim": False,
        "precision": "explicit E4M3 per-tensor max QDQ; BF16 network tensor types",
        "fused_intermediate_bf16_rounding_verified": False,
        "upstream_vision_precision": calibration["effective_vision_precision"],
        "calibration_assets": calibration["assets"],
        "weights_sha256": digest(args.weights),
        "calibration_sha256": digest(args.calibration),
        "validation_sha256": digest(args.validation),
        "source_sha256": digest(Path(__file__)),
        "trt_version": trt.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "nvidia_smi": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "engines": records,
        "complete_17_layers": sorted(args.layers) == list(range(17)),
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "calibration", "validation", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0], choices=range(17))
    p.add_argument("--workspace-gib", type=float, default=2.0)
    p.add_argument("--warmups", type=int, default=20)
    p.add_argument("--samples", type=int, default=100)
    main(p.parse_args())
