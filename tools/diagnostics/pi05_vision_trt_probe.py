"""Build and compare diagnostic TensorRT engines for frozen PI0.5 vision.

This is intentionally separate from the native runtime. It exports the exact
frozen TorchScript module to static-shape ONNX, builds batch-1 or batch-2
engines, checks real fixture views, and measures isolated vision latency.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import traceback

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def latency(torch, call, warmups: int, samples: int) -> dict:
    for _ in range(warmups):
        call()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)))
    return {
        "samples_ms": values,
        "mean_ms": statistics.fmean(values),
        "p50_ms": quantile(values, 0.5),
        "p95_ms": quantile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
        "warmups": warmups,
        "samples": samples,
        "quantile_method": "linear rank (n-1)*q",
    }


def tensor_bytes(tensor) -> memoryview:
    value = tensor.detach().cpu().contiguous()
    if str(value.dtype) == "torch.bfloat16":
        value = value.view(__import__("torch").uint16)
    return memoryview(value.numpy()).cast("B")


def model_identity(model) -> dict:
    value_hash = hashlib.sha256()
    metadata = []
    total = 0
    dtypes = Counter()
    for name, value in model.named_parameters():
        shape = list(value.shape)
        dtype = str(value.dtype).removeprefix("torch.")
        metadata.append({"name": name, "shape": shape, "dtype": dtype, "elements": value.numel()})
        value_hash.update(name.encode() + b"\0")
        value_hash.update(json.dumps(shape).encode() + b"\0" + dtype.encode() + b"\0")
        value_hash.update(tensor_bytes(value))
        total += value.numel()
        dtypes[dtype] += value.numel()
    structure = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    layer_count = len(list(model.tower.vision_model.encoder.layers.named_children()))
    if total != 414_803_696 or layer_count != 27:
        raise ValueError(
            f"Frozen PI0.5 vision structure differs: {total} parameters, {layer_count} layers"
        )
    required = {
        "tower.vision_model.embeddings.patch_embedding.weight": [1152, 3, 14, 14],
        "tower.vision_model.embeddings.position_embedding.weight": [256, 1152],
        "tower.vision_model.encoder.layers.26.mlp.fc2.weight": [1152, 4304],
        "projector.linear.weight": [2048, 1152],
    }
    found = {row["name"]: row["shape"] for row in metadata}
    if any(found.get(name) != shape for name, shape in required.items()):
        raise ValueError("Frozen PI0.5 vision required weight shapes differ")
    return {
        "parameter_count": total,
        "encoder_layers": layer_count,
        "parameter_elements_by_dtype": dict(sorted(dtypes.items())),
        "state_structure_sha256": structure,
        "state_values_sha256": value_hash.hexdigest(),
        "required_weight_shapes": required,
    }


def eager_vision(torch, vision: Path, device: str):
    """Rebuild the pinned eager class and assign the frozen tensor objects."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    config = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        num_channels=3,
        image_size=224,
        patch_size=14,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    config.vision_use_head = False

    class Projector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1152, 2048, bias=True)

        def forward(self, value):
            return self.linear(value)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tower = SiglipVisionModel(config)
            self.projector = Projector()

        def forward(self, image):
            # The pinned exporter explicitly cast the FP32 patch+position sum
            # to the first encoder norm's dtype. Transformers 5 removed that
            # cast, so retain it here rather than changing frozen arithmetic.
            body = self.tower.vision_model
            hidden = body.embeddings(image)
            hidden = hidden.to(dtype=body.encoder.layers[0].layer_norm1.weight.dtype)
            hidden = body.encoder(inputs_embeds=hidden).last_hidden_state
            return self.projector(body.post_layernorm(hidden))

    scripted = torch.jit.load(str(vision), map_location="cpu").eval()
    model = Vision().eval()
    state = scripted.state_dict()
    position_ids = state.pop("tower.vision_model.embeddings.position_ids")
    if not torch.equal(position_ids, model.tower.vision_model.embeddings.position_ids):
        raise ValueError("Frozen PI0.5 vision position IDs differ")
    model.load_state_dict(state, strict=True, assign=True)
    del scripted
    return model.to(device)


def export_onnx(torch, vision: Path, output: Path, precision: str, batch: int):
    model = eager_vision(torch, vision, "cuda:0")
    if precision == "fp16":
        model = model.half()
        example = torch.zeros(batch, 3, 224, 224, dtype=torch.float16, device="cuda:0")
    elif precision == "bf16":
        example = torch.zeros(batch, 3, 224, 224, dtype=torch.float32, device="cuda:0")
    else:
        raise ValueError(precision)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            example,
            str(output),
            input_names=["image"],
            output_names=["features"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            external_data=True,
        )
    del model, example
    torch.cuda.empty_cache()


def build_engine(
    trt, onnx_path: Path, engine_path: Path, precision: str, workspace_gib: int
) -> dict:
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    flag = trt.BuilderFlag.FP16 if precision == "fp16" else trt.BuilderFlag.BF16
    config.set_flag(flag)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build returned no serialized network")
    engine_path.write_bytes(serialized)
    return {
        "network_inputs": [
            {
                "name": network.get_input(i).name,
                "shape": list(network.get_input(i).shape),
                "dtype": str(network.get_input(i).dtype),
            }
            for i in range(network.num_inputs)
        ],
        "network_outputs": [
            {
                "name": network.get_output(i).name,
                "shape": list(network.get_output(i).shape),
                "dtype": str(network.get_output(i).dtype),
            }
            for i in range(network.num_outputs)
        ],
        "workspace_gib": workspace_gib,
        "builder_flag": precision,
    }


class TrtRunner:
    def __init__(self, torch, trt, path: Path):
        self.torch, self.trt = torch, trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError("TensorRT engine deserialization failed")
        self.context = self.engine.create_execution_context()
        self.inputs = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
        ]
        self.outputs = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
            == trt.TensorIOMode.OUTPUT
        ]
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise ValueError(f"Unexpected TensorRT IO: {self.inputs}, {self.outputs}")

    def _dtype(self, name: str):
        value = str(self.engine.get_tensor_dtype(name)).lower()
        mapping = {
            "float32": self.torch.float32,
            "float": self.torch.float32,
            "float16": self.torch.float16,
            "half": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
            "bf16": self.torch.bfloat16,
            "datatype.float": self.torch.float32,
            "datatype.half": self.torch.float16,
            "datatype.bf16": self.torch.bfloat16,
        }
        if value not in mapping:
            raise ValueError(f"Unsupported TensorRT tensor dtype {value}")
        return mapping[value]

    def __call__(self, value):
        name, output_name = self.inputs[0], self.outputs[0]
        value = value.to(dtype=self._dtype(name)).contiguous()
        if not self.context.set_input_shape(name, tuple(value.shape)):
            raise ValueError("TensorRT rejected input shape")
        shape = tuple(self.context.get_tensor_shape(output_name))
        output = self.torch.empty(shape, dtype=self._dtype(output_name), device=value.device)
        self.context.set_tensor_address(name, value.data_ptr())
        self.context.set_tensor_address(output_name, output.data_ptr())
        if not self.context.execute_async_v3(self.torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return output

    def identity(self) -> dict:
        result = {
            "num_io_tensors": self.engine.num_io_tensors,
            "num_layers": self.engine.num_layers,
            "device_memory_size": self.engine.device_memory_size,
            "io": [],
        }
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            result["io"].append(
                {
                    "name": name,
                    "mode": str(self.engine.get_tensor_mode(name)),
                    "shape": list(self.engine.get_tensor_shape(name)),
                    "dtype": str(self.engine.get_tensor_dtype(name)),
                }
            )
        return result


def comparison(torch, expected, actual) -> dict:
    left, right = expected.float(), actual.float()
    difference = (left - right).abs()
    row = {
        "expected_dtype": str(expected.dtype),
        "actual_dtype": str(actual.dtype),
        "shape": list(actual.shape),
        "finite": bool(torch.isfinite(actual).all().item()),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "rmse": float(torch.sqrt(torch.mean((left - right) ** 2)).item()),
        "max_expected_abs": float(left.abs().max().item()),
    }
    row["max_rel"] = float((difference / left.abs().clamp_min(1e-6)).max().item())
    if expected.dtype == actual.dtype:
        if expected.dtype == torch.bfloat16:
            row["bit_mismatches"] = int(
                torch.count_nonzero(expected.view(torch.int16) != actual.view(torch.int16)).item()
            )
        elif expected.dtype == torch.float16:
            row["bit_mismatches"] = int(
                torch.count_nonzero(expected.view(torch.int16) != actual.view(torch.int16)).item()
            )
    return row


def output_contract(torch, expected, actual, expected_shape=(1, 256, 2048)) -> dict:
    return {
        "expected_shape": list(expected.shape),
        "actual_shape": list(actual.shape),
        "expected_dtype": str(expected.dtype),
        "actual_dtype": str(actual.dtype),
        "expected_finite": bool(torch.isfinite(expected).all().item()),
        "actual_finite": bool(torch.isfinite(actual).all().item()),
        "shape_ok": tuple(expected.shape) == expected_shape
        and tuple(actual.shape) == expected_shape,
        "dtype_ok": expected.dtype == torch.bfloat16 and actual.dtype == torch.bfloat16,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp16", "bf16"), action="append", required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2), action="append", required=True)
    parser.add_argument("--expect-vision-sha256")
    parser.add_argument(
        "--fixture-contract",
        choices=("historical-strict", "target-sm90-reference"),
        default="historical-strict",
    )
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--workspace-gib", type=int, default=12)
    parser.add_argument(
        "--engine",
        type=Path,
        help="Reuse one existing engine; requires one precision and one batch",
    )
    args = parser.parse_args()

    import torch
    import tensorrt as trt
    import onnx

    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    report = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-frozen-torchscript-vs-tensorrt-vision-diagnostic",
        "vision_sha256": sha256(args.vision),
        "fixture_sha256": sha256(args.fixture),
        "probe_sha256": sha256(Path(__file__)),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "tensorrt_version": trt.__version__,
        "onnx_version": onnx.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "fixture_contract": args.fixture_contract,
        "cases": [],
        "limitations": [
            "Vision-only diagnostic; no native integration or task-quality claim.",
            "TensorRT precision conversion is compared to frozen mixed-FP32/BF16 TorchScript.",
        ],
    }
    try:
        if args.expect_vision_sha256 and report["vision_sha256"] != args.expect_vision_sha256:
            raise ValueError("Frozen vision artifact hash differs")
        frozen_cpu = torch.jit.load(str(args.vision), map_location="cpu").eval()
        report["model_identity"] = model_identity(frozen_cpu)
        del frozen_cpu
        with np.load(args.fixture, allow_pickle=False) as archive:
            indices = sorted(
                int(key.removeprefix("image_"))
                for key in archive.files
                if key.startswith("image_") and key.removeprefix("image_").isdigit()
            )
            images = [torch.from_numpy(archive[f"image_{i}"].copy()) for i in indices]
            fixture_outputs = [
                torch.from_numpy(archive[f"output_{i}"].copy().view(np.int16)).view(torch.bfloat16)
                for i in indices
            ]
        if indices != [0, 1, 2] or any(tuple(x.shape) != (1, 3, 224, 224) for x in images):
            raise ValueError("Real PI0.5 vision fixture coverage differs")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        frozen = torch.jit.load(str(args.vision), map_location="cuda:0").eval()
        with torch.inference_mode():
            fixture_checks = []
            target_outputs = []
            for index, (image, expected) in enumerate(zip(images, fixture_outputs, strict=True)):
                device_image = image.cuda().contiguous(memory_format=torch.channels_last)
                actual = frozen(device_image).cpu()
                expected_shape = (1, 256, 2048)
                validity = output_contract(torch, expected, actual, expected_shape)
                target_outputs.append(actual)
                row = {"index": index, "input_stride": list(device_image.stride()), **validity}
                if tuple(expected.shape) == tuple(actual.shape):
                    row.update(comparison(torch, expected, actual))
                fixture_checks.append(row)
            report["torchscript_fixture_checks"] = fixture_checks
            if any(
                not row["shape_ok"]
                or not row["dtype_ok"]
                or not row["expected_finite"]
                or not row["actual_finite"]
                for row in fixture_checks
            ):
                raise ValueError(
                    f"Fixture/target output shape, dtype, or finiteness differs: {fixture_checks}"
                )
            if args.fixture_contract == "historical-strict" and any(
                row["bit_mismatches"] for row in fixture_checks
            ):
                raise ValueError(
                    f"Frozen TorchScript no longer reproduces fixture: {fixture_checks}"
                )
            if args.fixture_contract == "target-sm90-reference":
                if tuple(torch.cuda.get_device_capability(0)) != (9, 0):
                    raise ValueError(
                        "Target SM90 reference contract requires compute capability 9.0"
                    )
                if (
                    report["vision_sha256"]
                    != "925cbaaafd22029a53132d702c43b1463a8fbf27ac21c3d164187a8f2ea5d133"
                    or report["fixture_sha256"]
                    != "fcfec8f94aabf075326378c75f923beeaeccf4ee9bf9fbc0cbf04df693ebc9a8"
                ):
                    raise ValueError(
                        "Target reference mode requires the frozen SM89 historical artifact and fixture"
                    )
                report["historical_fixture_origin"] = {
                    "gpu": "NVIDIA GeForce RTX 4090 D",
                    "compute_capability": [8, 9],
                    "torch_version": "2.7.1+cu126",
                    "cuda_runtime_version": "12.6",
                    "interpretation": "identity-bound historical comparison; numerical approval is separate",
                }
                raw_outputs = []
                for index, actual in enumerate(target_outputs):
                    path = args.out / f"target-reference-output-{index}.bf16"
                    path.write_bytes(tensor_bytes(actual))
                    raw_outputs.append(
                        {
                            "index": index,
                            "path": path.name,
                            "sha256": sha256(path),
                            "bytes": path.stat().st_size,
                            "shape": list(actual.shape),
                            "dtype": str(actual.dtype),
                        }
                    )
                report["target_reference_outputs"] = raw_outputs
                derived = args.out / "target-reference-fixture.npz"
                np.savez(
                    derived,
                    **{
                        **{f"image_{index}": image.numpy() for index, image in enumerate(images)},
                        **{
                            f"output_{index}": value.view(torch.int16).numpy()
                            for index, value in enumerate(target_outputs)
                        },
                    },
                )
                derived_record = {
                    "schema_version": 1,
                    "kind": "pi05-sm90-derived-vision-reference",
                    "status": "identity_and_same_target_hard_checks_pending",
                    "source_vision_sha256": report["vision_sha256"],
                    "historical_fixture_sha256": report["fixture_sha256"],
                    "target_reference_fixture": {
                        "path": derived.name,
                        "sha256": sha256(derived),
                        "bytes": derived.stat().st_size,
                    },
                    "gpu": report["gpu"],
                    "gpu_uuid": report["gpu_uuid"],
                    "compute_capability": report["compute_capability"],
                    "torch_version": report["torch_version"],
                    "cuda_runtime_version": report["cuda_runtime_version"],
                    "raw_outputs": raw_outputs,
                    "historical_comparison": fixture_checks,
                    "numerical_approval": "pending_independent_review",
                }
                derived_receipt = args.out / "target-reference-receipt.json"
                derived_receipt.write_text(
                    json.dumps(derived_record, indent=2, sort_keys=True) + "\n"
                )
                report["target_reference_artifacts"] = {
                    "fixture": derived_record["target_reference_fixture"],
                    "receipt": {
                        "path": derived_receipt.name,
                        "sha256": sha256(derived_receipt),
                        "bytes": derived_receipt.stat().st_size,
                    },
                }
                repeat_checks = []
                for index, (image, expected) in enumerate(zip(images, target_outputs, strict=True)):
                    device_image = image.cuda().contiguous(memory_format=torch.channels_last)
                    repeated = frozen(device_image).cpu()
                    validity = output_contract(torch, expected, repeated, expected_shape)
                    row = {"index": index, **validity}
                    if tuple(expected.shape) == tuple(repeated.shape):
                        row.update(comparison(torch, expected, repeated))
                    repeat_checks.append(row)
                report["target_repeat_checks"] = repeat_checks
                if any(
                    not row["shape_ok"]
                    or not row["dtype_ok"]
                    or not row["expected_finite"]
                    or not row["actual_finite"]
                    for row in repeat_checks
                ):
                    raise ValueError(
                        f"Target repeat output shape, dtype, or finiteness differs: {repeat_checks}"
                    )
                if any(row["bit_mismatches"] for row in repeat_checks):
                    raise ValueError(f"Target frozen TorchScript repeat differs: {repeat_checks}")
        eager = eager_vision(torch, args.vision, "cuda:0")
        with torch.inference_mode():
            eager_checks = []
            for index, image in enumerate(images):
                device_image = image.cuda().contiguous(memory_format=torch.channels_last)
                expected, actual = frozen(device_image), eager(device_image)
                validity = output_contract(torch, expected, actual)
                row = {"index": index, **validity}
                if tuple(expected.shape) == tuple(actual.shape):
                    row.update(comparison(torch, expected, actual))
                eager_checks.append(row)
            report["eager_fixture_checks"] = eager_checks
            if any(
                not row["shape_ok"]
                or not row["dtype_ok"]
                or not row["expected_finite"]
                or not row["actual_finite"]
                for row in eager_checks
            ):
                raise ValueError(
                    f"Pinned eager vision output shape, dtype, or finiteness differs: {eager_checks}"
                )
            if any(row["bit_mismatches"] for row in eager_checks):
                raise ValueError(
                    f"Pinned eager vision differs from frozen TorchScript: {eager_checks}"
                )
        if args.fixture_contract == "target-sm90-reference":
            derived_record.update(
                status="same_target_repeat_and_eager_bitwise_shape_dtype_finiteness_passed",
                target_repeat_checks=repeat_checks,
                eager_fixture_checks=eager_checks,
                hard_gates={
                    "shape": [1, 256, 2048],
                    "dtype": "torch.bfloat16",
                    "finite": True,
                    "same_target_repeat_bitwise": True,
                    "eager_vs_torchscript_bitwise": True,
                },
            )
            derived_receipt.write_text(json.dumps(derived_record, indent=2, sort_keys=True) + "\n")
            report["target_reference_artifacts"]["receipt"] = {
                "path": derived_receipt.name,
                "sha256": sha256(derived_receipt),
                "bytes": derived_receipt.stat().st_size,
            }
        del eager
        torch.cuda.empty_cache()

        if args.engine is not None and (len(set(args.precision)) != 1 or len(set(args.batch)) != 1):
            raise ValueError("--engine requires exactly one precision and one batch")

        for precision in dict.fromkeys(args.precision):
            for batch in dict.fromkeys(args.batch):
                case_dir = args.out / f"{precision}-b{batch}"
                case_dir.mkdir()
                if args.engine is not None:
                    engine_path = args.engine.resolve(strict=True)
                    onnx_identity = []
                    build = {"reused_engine": str(engine_path)}
                else:
                    onnx_path, engine_path = case_dir / "vision.onnx", case_dir / "vision.engine"
                    export_onnx(torch, args.vision, onnx_path, precision, batch)
                    onnx.checker.check_model(onnx.load(str(onnx_path), load_external_data=True))
                    onnx_files = sorted(
                        path for path in case_dir.glob("vision.onnx*") if path.is_file()
                    )
                    onnx_identity = [
                        {"name": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
                        for path in onnx_files
                    ]
                    report["last_onnx_identity"] = onnx_identity
                    try:
                        build = build_engine(
                            trt, onnx_path, engine_path, precision, args.workspace_gib
                        )
                    finally:
                        # ONNX is a reproducible, large intermediate. Keep its
                        # identity but release scarce host storage after parsing.
                        for path in onnx_files:
                            path.unlink(missing_ok=True)
                runner = TrtRunner(torch, trt, engine_path)
                groups = (
                    [[index] for index in indices] if batch == 1 else [indices[:2], indices[1:3]]
                )
                parity_groups = []
                with torch.inference_mode():
                    for group in groups:
                        grouped = torch.cat([images[index] for index in group], dim=0).cuda()
                        expected_group = frozen(
                            grouped.contiguous(memory_format=torch.channels_last)
                        )
                        actual_group = runner(grouped.contiguous())
                        torch.cuda.synchronize()
                        parity_groups.append(
                            {"views": group, **comparison(torch, expected_group, actual_group)}
                        )
                selected = [images[index] for index in groups[0]]
                candidate_input = torch.cat(selected, dim=0).cuda().contiguous()
                oracle_input = candidate_input.contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    expected = frozen(oracle_input)
                    actual = runner(candidate_input)
                    torch.cuda.synchronize()
                    parity = comparison(torch, expected, actual)
                    oracle_latency = latency(
                        torch, lambda: frozen(oracle_input), args.warmups, args.samples
                    )
                    trt_latency = latency(
                        torch, lambda: runner(candidate_input), args.warmups, args.samples
                    )
                case = {
                    "precision": precision,
                    "batch": batch,
                    "views": indices[:batch],
                    "onnx_artifacts": onnx_identity,
                    "engine_sha256": sha256(engine_path),
                    "engine_bytes": engine_path.stat().st_size,
                    "build": build,
                    "engine": runner.identity(),
                    "parity": parity,
                    "parity_groups": parity_groups,
                    "torchscript_latency": oracle_latency,
                    "tensorrt_latency": trt_latency,
                }
                report["cases"].append(case)
                (case_dir / "result.json").write_text(
                    json.dumps(case, indent=2, sort_keys=True) + "\n"
                )
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
