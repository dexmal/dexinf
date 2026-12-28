#!/usr/bin/env python3
"""Rebind frozen PI0.5 FP8 ranges to freshly built target runtime assets.

This does not claim fresh calibration. It preserves every recorded range and
cohort identity, records the original report and range payload hashes, and
updates only the runtime asset identity used to build and validate new engines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path: Path) -> dict:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}


def payload_sha(report: dict) -> str:
    payload = {key: report[key] for key in ("activation", "cohort", "geometry", "layers", "noise")}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def rebind(source: Path, role: str, assets: dict) -> dict:
    report = json.loads(source.read_text())
    if (
        report.get("format_version") != 2
        or report.get("role") != role
        or report.get("scope") != f"pi05-prefix-fp8-native-{role}-ranges"
        or report.get("quality_claim") is not False
    ):
        raise ValueError(f"Original PI0.5 {role} range report differs")
    original_assets = report["assets"]
    if original_assets.get("weights_sha256") != assets["weights_sha256"]:
        raise ValueError("Imported FP8 ranges use different frozen prefix weights")
    if original_assets.get("vision_sha256") != assets["vision_sha256"]:
        raise ValueError("Imported FP8 ranges use a different TorchScript vision model")
    origin = record(source)
    report["scope"] = f"pi05-prefix-fp8-imported-{role}-ranges"
    report["created_at_utc8"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    report["assets"] = assets
    report["imported_scale_source"] = {
        "report": origin,
        "scope": f"pi05-prefix-fp8-native-{role}-ranges",
        "original_assets": original_assets,
        "range_payload_sha256": payload_sha(report),
        "fresh_calibration_claim": False,
        "ranges_unchanged": True,
    }
    return report


def main(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise FileExistsError(args.out)
    assets = {
        "bundle_manifest_sha256": args.bundle_manifest_sha256,
        "library": str(args.native_library.resolve(strict=True)),
        "library_sha256": sha256(args.native_library),
        "vision": str(args.vision.resolve(strict=True)),
        "vision_backend": "fp16_tensorrt_batch2",
        "vision_sha256": sha256(args.vision),
        "vision_trt_engine": str(args.vision_engine.resolve(strict=True)),
        "vision_trt_engine_sha256": sha256(args.vision_engine),
        "vision_trt_helper": str(args.vision_helper.resolve(strict=True)),
        "vision_trt_helper_sha256": sha256(args.vision_helper),
        "weights": str(args.weights.resolve(strict=True)),
        "weights_sha256": sha256(args.weights),
    }
    calibration = rebind(args.calibration, "calibration", assets)
    validation = rebind(args.validation, "validation", assets)
    if (
        calibration["imported_scale_source"]["range_payload_sha256"]
        == validation["imported_scale_source"]["range_payload_sha256"]
    ):
        raise ValueError("Calibration and validation range payloads unexpectedly match")
    capture = validation.get("validation_capture", {})
    expected_capture = capture.get("sha256")
    if (
        capture.get("file") != "validation.npz"
        or not expected_capture
        or sha256(args.validation_capture) != expected_capture
    ):
        raise ValueError("Original FP8 validation capture identity differs")
    args.out.mkdir(parents=True)
    for name, value in (("calibration.json", calibration), ("validation.json", validation)):
        (args.out / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    shutil.copy2(args.validation_capture, args.out / "validation.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "calibration",
        "validation",
        "weights",
        "native-library",
        "vision",
        "vision-engine",
        "vision-helper",
        "validation-capture",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    main(parser.parse_args())
