"""Calibrate NVFP4 global ranges against a recorded image cohort.

Only ranges are fitted. This does not establish closed-loop task quality.
"""

from __future__ import annotations
import argparse
from dexinf.artifacts import hash_file as sha256
import json
from pathlib import Path
import numpy as np


def verify_calibration(path, weight_sha256, vision_sha256, *, prefix_tokens=968, scale_source=None):
    if prefix_tokens not in (968, 522):
        raise ValueError("Pi05 calibration requires a 968- or 522-token bucket")
    source = prefix_tokens if scale_source is None else scale_source
    if source != prefix_tokens:
        raise ValueError("Pi05 NVFP4 calibration scale geometry differs")
    report = json.loads(Path(path).read_text())
    if (
        report.get("scope") != "pi05-thor-nvfp4-calibration"
        or report.get("effective_weight_sha256") != weight_sha256
        or report.get("vision_sha256") != vision_sha256
        or set(report.get("global_scales", {})) != {str(source)}
    ):
        raise ValueError("Pi05 NVFP4 calibration identity differs")
    for values in report["global_scales"].values():
        value = np.asarray(values, dtype=np.float32)
        if value.shape != (17, 2) or not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError("Pi05 NVFP4 calibration requires positive finite 17x2 ranges")
    return report


def cohort(path):
    import torch
    from dexinf.client import _encode_image

    pixels = np.load(path, allow_pickle=False)["pixel_values"]
    if (
        pixels.ndim != 4
        or pixels.shape[1] != 3
        or len(pixels) % 2
        or not np.isfinite(pixels).all()
        or pixels.min() < -1.01
        or pixels.max() > 1.01
    ):
        raise ValueError("Expected normalized NCHW camera pairs")
    pixels = torch.nn.functional.interpolate(
        torch.from_numpy(pixels.copy()).float(),
        (224, 224),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    images = (
        ((pixels + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    )
    prompts = (
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "open the top drawer of the cabinet",
        "put the bowl on the plate",
        "turn on the stove",
        "put the yellow and white mug in the microwave and close it",
        "put both the alphabet soup and the tomato sauce in the basket",
        "push the plate to the front of the stove",
        "pick up the book and place it in the back compartment of the caddy",
    )
    return [
        {
            "schema_version": 1,
            "instruction": prompts[i % len(prompts)],
            "request_id": f"calibration-{i}",
            "state": [0.0] * 8,
            "images": {
                "agentview_image": _encode_image(images[2 * i]),
                "robot0_eye_in_hand_image": _encode_image(images[2 * i + 1]),
            },
        }
        for i in range(len(images) // 2)
    ]


def calibrate(args):
    from dexinf.models.pi05.building.calibration_prefix import PrefixCalibration

    if args.out.exists():
        raise FileExistsError(args.out)
    if not np.isfinite(args.margin) or args.margin < 1.0:
        raise ValueError("Calibration margin must be finite and at least one")
    root = args.root
    requests = cohort(args.images)
    backend = PrefixCalibration(
        getattr(args, "model", None) or root / "hf-model",
        getattr(args, "vision", None) or root / "hf-vision/pi05-vision.ts",
        getattr(args, "vision_report", None) or root / "hf-vision/report.json",
        args.native,
        device="cuda:0",
        prefix_execution="device_kv",
        expert_execution="full_graph",
        vision_engine=args.vision_engine,
    )
    try:
        values = []
        prefix_tokens = getattr(backend, "prefix_tokens", 968)
        long_request = dict(requests[0])
        long_request["instruction"] = "put the bowl on the plate " * 30
        for request in [*requests, long_request]:
            backend.infer(request)
            values.append(backend.prefix.quantization_scales().copy())
        maxima = np.max(values, axis=0)
        print(f"Calibrated {prefix_tokens} tokens from {len(values)} requests", flush=True)
        report = {
            "schema_version": 1,
            "scope": "pi05-thor-nvfp4-calibration",
            "effective_weight_sha256": backend.manifest["effective_weight_sha256"],
            "vision_sha256": sha256(args.vision_engine),
            "cohort_sha256": sha256(args.images),
            "camera_pairs": len(requests),
            "prompts": [r["instruction"] for r in requests],
            "margin": args.margin,
            "observed_global_scales": {str(prefix_tokens): maxima.tolist()},
            "global_scales": {str(prefix_tokens): (maxima * np.float32(args.margin)).tolist()},
            "quality_validated": False,
            "method": "max-amax-over-cohort / (448*6), per layer and input/down",
            "script_sha256": sha256(__file__),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "native", "vision-engine", "images", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model", "vision", "vision-report"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--margin", type=float, default=1.05)
    calibrate(parser.parse_args())
