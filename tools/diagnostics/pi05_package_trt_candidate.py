#!/usr/bin/env python3
"""Create a hash-bound input plan for optional PI0.5 TensorRT bundle assets."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle
from tools.scripts.pi05_build_libtorch_vision import sha256
from dexinf.models.pi05.building.native import (
    cuda_product_token,
    validate_cuda_target,
    validate_target_contract,
)


def file(path: Path) -> dict:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"TRT asset is not a regular file: {path}")
    return {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}


def range_payload_sha(report: dict) -> str:
    payload = {key: report[key] for key in ("activation", "cohort", "geometry", "layers", "noise")}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def compatible_prefix_identity(candidate_manifest: dict) -> tuple[str, str]:
    if candidate_manifest.get("model_variant") == "snapflow1":
        proof = candidate_manifest.get("frozen_prefix_proof", {})
        weights = proof.get("base_weights_sha256")
        effective = proof.get("base_effective_weight_sha256")
    else:
        weights = candidate_manifest["files"]["model/weights.safetensors"]["sha256"]
        effective = candidate_manifest["effective_weight_sha256"]
    if not weights or not effective:
        raise ValueError("PI0.5 compatible prefix weight identity missing")
    return weights, effective


def helper_record(directory: Path, provider_override: Path | None = None) -> tuple[dict, dict]:
    manifest_path = directory.resolve(strict=True) / "build-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    library = directory / "libpi05-vision-trt.so"
    if (
        manifest.get("scope") != "pi05-vision-trt-isolated-helper-build"
        or manifest.get("output_sha256") != sha256(library)
        or manifest.get("runtime_getInferLibVersion") != 101601
        or manifest.get("python_tensorrt_version") != "10.16.1.11"
        or manifest.get("compiled_tensorrt") != {"major": 10, "minor": 16, "patch": 0, "build": 72}
        or set(manifest.get("abi_symbols", []))
        != {
            "pi05_vision_trt_create",
            "pi05_vision_trt_enqueue",
            "pi05_vision_trt_info",
            "pi05_vision_trt_destroy",
            "pi05_vision_trt_last_error",
            "pi05_prefix_trt_create",
            "pi05_prefix_trt_enqueue",
            "pi05_prefix_trt_info",
            "pi05_prefix_trt_destroy",
            "pi05_prefix_trt_last_error",
        }
    ):
        raise ValueError("PI0.5 TRT helper build identity differs")
    provider = (
        provider_override if provider_override is not None else Path(manifest["trt_library"])
    ).resolve(strict=True)
    if sha256(provider) != manifest["trt_library_sha256"]:
        raise ValueError("PI0.5 TRT provider differs from helper build")
    return (
        {
            "library": file(library),
            "build_manifest": file(manifest_path),
            "source_sha256": manifest["source_sha256"],
            "runtime_version": manifest["python_tensorrt_version"],
            "runtime_get_infer_lib_version": manifest["runtime_getInferLibVersion"],
            "compiled_headers": manifest["compiled_tensorrt"],
            "header_runtime_note": manifest["header_runtime_version_note"],
        },
        {"soname": "libnvinfer.so.10", **file(provider)},
    )


def build(args: argparse.Namespace) -> dict:
    candidate = Path(args.candidate).resolve(strict=True)
    candidate_manifest = verify_candidate_bundle(candidate)
    compatible_weights_sha256, compatible_effective_sha256 = compatible_prefix_identity(
        candidate_manifest
    )
    cuda_target = validate_cuda_target(args.cuda_target)
    native_manifest = json.loads((candidate / "native/build-manifest.json").read_text())
    if native_manifest.get("target") != cuda_target:
        raise ValueError("PI0.5 candidate/TRT CUDA targets differ")
    target_contract = validate_target_contract(cuda_target, native_manifest.get("target_contract"))
    expected_capability = [target_contract["major"], target_contract["minor"]]
    helper, provider = helper_record(Path(args.helper_dir), args.provider)
    evidence_path = Path(args.evidence).resolve(strict=True)
    evidence = json.loads(evidence_path.read_text())
    if evidence.get("quality_claim") is True:
        raise ValueError("TRT evidence claims quality")
    if args.prefix_tokens not in (544, 712, 968):
        raise ValueError("PI0.5 TRT supports only explicit 544/712/968 geometry")
    evidence_gpu = evidence.get("gpu")
    if cuda_target == "sm_90" and (
        not isinstance(evidence_gpu, str) or cuda_product_token(target_contract) not in evidence_gpu
    ):
        raise ValueError("PI0.5 TRT evidence GPU product differs")
    assets: dict[str, object] = {
        "helper": helper["library"],
        "provider": provider,
        "evidence": file(evidence_path),
        "source_vision": file(candidate / "vision/pi05-vision.ts"),
    }
    provenance = {
        "schema_version": 1,
        "kind": f"pi05-{args.backend}-trt-provenance",
        "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "source_model_sha256": candidate_manifest["source_model_sha256"],
        "effective_weight_sha256": compatible_effective_sha256,
        "vision_sha256": assets["source_vision"]["sha256"],
        "prefix_tokens": args.prefix_tokens,
        "precision": args.precision,
        "target": {
            "name": target_contract["name"],
            "compute_capability": target_contract["compute_capability"],
            "gpu": evidence_gpu,
        },
        "helper": {
            **{key: value for key, value in helper.items() if key != "library"},
            "library": {key: value for key, value in helper["library"].items() if key != "path"},
        },
        "tensorrt_provider": {key: value for key, value in provider.items() if key != "path"},
        "evidence_sha256": assets["evidence"]["sha256"],
        "quality_claim": False,
    }
    if args.backend == "vision":
        if args.precision != "fp16" or args.layer_mask is not None or len(args.engine) != 1:
            raise ValueError("Vision TRT requires one FP16 batch-2 engine")
        case = next(
            (
                case
                for case in evidence.get("cases", [])
                if case.get("batch") == 2 and case.get("precision") == "fp16"
            ),
            None,
        )
        engine = file(Path(args.engine[0]))
        evidence_capability = evidence.get("compute_capability")
        if (
            case is None
            or evidence.get("scope") != "pi05-frozen-torchscript-vs-tensorrt-vision-diagnostic"
            or (
                evidence_capability != expected_capability
                and not (cuda_target == "sm_89" and evidence_capability is None)
            )
            or evidence.get("vision_sha256") != sha256(candidate / "vision/pi05-vision.ts")
            or case.get("engine_sha256") != engine["sha256"]
            or case.get("engine_bytes") != engine["size_bytes"]
            or case.get("build", {}).get("network_inputs")
            != [{"dtype": "DataType.HALF", "name": "image", "shape": [2, 3, 224, 224]}]
            or case.get("build", {}).get("network_outputs")
            != [{"dtype": "DataType.HALF", "name": "features", "shape": [2, 256, 2048]}]
        ):
            raise ValueError("PI0.5 vision TRT engine/evidence contract differs")
        assets["engine"] = engine
        provenance.update(
            {
                "vision_sha256": evidence["vision_sha256"],
                "batch": 2,
                "input_shape": [2, 3, 224, 224],
                "output_shape": [2, 256, 2048],
                "engine": {key: value for key, value in engine.items() if key != "path"},
            }
        )
    else:
        if args.precision != "fp8_e4m3" or args.layer_mask is None:
            raise ValueError("Prefix TRT requires FP8 E4M3 and an explicit layer mask")
        mask = int(args.layer_mask, 0)
        if mask == 0 or mask & ~0x1FFFF or len(args.engine) != mask.bit_count():
            raise ValueError("Prefix TRT layer mask/engine count differs")
        engines = {}
        for value in args.engine:
            item = file(Path(value))
            name = Path(value).name
            if name not in {
                f"layer_{layer:02}.engine" for layer in range(17) if mask & (1 << layer)
            }:
                raise ValueError(f"Unexpected prefix TRT engine name: {name}")
            engines[name] = item
        if set(engines) != {
            f"layer_{layer:02}.engine" for layer in range(17) if mask & (1 << layer)
        }:
            raise ValueError("Prefix TRT engine inventory differs")
        calibration_path = Path(args.calibration).resolve(strict=True)
        validation_path = Path(args.validation).resolve(strict=True)
        calibration, validation = [
            json.loads(path.read_text()) for path in (calibration_path, validation_path)
        ]
        calibration_asset, validation_asset = file(calibration_path), file(validation_path)
        expected_layers = {str(layer) for layer in range(17) if mask & (1 << layer)}
        weights_sha256 = compatible_weights_sha256
        if (
            evidence.get("scope") != "pi05-prefix-fp8-bf16-boundary-candidate"
            or evidence.get("status") != "complete"
            or evidence.get("complete_17_layers") is not True
            or evidence.get("geometry", {}).get("prefix_tokens") != args.prefix_tokens
            or evidence.get("geometry", {}).get("boundary_dtype") != "bfloat16"
            or evidence.get("weights_sha256") != weights_sha256
            or evidence.get("calibration_sha256") != calibration_asset["sha256"]
            or evidence.get("validation_sha256") != validation_asset["sha256"]
            or evidence.get("calibration_assets") != calibration.get("assets")
            or evidence.get("upstream_vision_precision")
            != calibration.get("effective_vision_precision")
            or set(evidence.get("engines", {})) != {str(i) for i in range(17)}
            or evidence.get("compute_capability") != expected_capability
            or evidence.get("trt_version") != "10.16.1.11"
        ):
            raise ValueError("PI0.5 prefix TRT evidence identity differs")
        for role, report, count in (
            ("calibration", calibration, 120),
            ("validation", validation, 40),
        ):
            if (
                report.get("scope")
                not in {
                    f"pi05-prefix-fp8-native-{role}-ranges",
                    f"pi05-prefix-fp8-imported-{role}-ranges",
                }
                or report.get("role") != role
                or report.get("geometry", {}).get("prefix_tokens") != args.prefix_tokens
                or report.get("geometry", {}).get("boundary_dtype") != "bfloat16"
                or report.get("cohort", {}).get("sample_count") != count
                or report.get("assets", {}).get("weights_sha256") != weights_sha256
                or report.get("assets", {}).get("vision_sha256")
                != sha256(candidate / "vision/pi05-vision.ts")
                or report.get("effective_vision_precision")
                != calibration.get("effective_vision_precision")
                or report.get("assets") != calibration.get("assets")
            ):
                raise ValueError(f"PI0.5 prefix TRT {role} native report differs")
            if report.get("scope") == f"pi05-prefix-fp8-imported-{role}-ranges":
                imported = report.get("imported_scale_source", {})
                if (
                    imported.get("scope") != f"pi05-prefix-fp8-native-{role}-ranges"
                    or imported.get("range_payload_sha256") != range_payload_sha(report)
                    or imported.get("fresh_calibration_claim") is not False
                    or imported.get("ranges_unchanged") is not True
                ):
                    raise ValueError(f"PI0.5 imported {role} scale provenance differs")
        for layer in expected_layers:
            engine = evidence["engines"][layer]
            name = f"layer_{int(layer):02}.engine"
            if (
                engine.get("file") != name
                or engine.get("sha256") != engines[name]["sha256"]
                or engine.get("bytes") != engines[name]["size_bytes"]
            ):
                raise ValueError(f"PI0.5 prefix TRT engine report differs: {name}")
        if set(engines) != {f"layer_{int(layer):02}.engine" for layer in expected_layers}:
            raise ValueError("PI0.5 requested prefix TRT mask differs from engine report")
        assets.update(
            {"engines": engines, "calibration": calibration_asset, "validation": validation_asset}
        )
        provenance.update(
            {
                "layer_mask": mask,
                "weights_file_sha256": weights_sha256,
                "engines": {
                    name: {k: v for k, v in item.items() if k != "path"}
                    for name, item in engines.items()
                },
                "calibration": {k: v for k, v in calibration_asset.items() if k != "path"},
                "validation": {k: v for k, v in validation_asset.items() if k != "path"},
                "effective_vision_precision": calibration["effective_vision_precision"],
            }
        )
    result = {
        "schema_version": 1,
        "kind": "pi05-trt-bundle-input",
        "backend": args.backend,
        "assets": assets,
        "provenance": provenance,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("vision", "prefix"), required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument(
        "--provider",
        type=Path,
        help="Relocated libnvinfer provider; hash must match helper build manifest",
    )
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--engine", type=Path, action="append", required=True)
    parser.add_argument("--prefix-tokens", type=int, required=True)
    parser.add_argument("--cuda-target", choices=("sm_89", "sm_90"), default="sm_89")
    parser.add_argument("--precision", choices=("fp16", "fp8_e4m3"), required=True)
    parser.add_argument("--layer-mask")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.backend == "prefix" and (parsed.calibration is None or parsed.validation is None):
        parser.error("prefix TRT requires --calibration and --validation")
    print(json.dumps(build(parsed)["provenance"], indent=2, sort_keys=True))
