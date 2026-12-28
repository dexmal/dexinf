"""Bind direct PI0.5 native-ABI output to the exact Rust TRT bundle output."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from dexinf.artifacts import hash_file, load_bundle


def errors(actual: np.ndarray, expected: np.ndarray) -> dict:
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "float32_mismatches": int(np.count_nonzero(actual != expected)),
        "max_abs": float(np.max(np.abs(difference))),
        "mean_abs": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--abi-result", type=Path, required=True)
    parser.add_argument("--abi-outputs", type=Path, required=True)
    parser.add_argument("--rust-trace", type=Path, required=True)
    parser.add_argument("--rust-result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_bundle(args.bundle, require_parity=False)
    bundle_sha256 = hash_file(args.bundle / "manifest.json")
    abi = json.loads(args.abi_result.read_text())
    rust_rows = [json.loads(line) for line in args.rust_trace.read_text().splitlines()]
    rust_result = json.loads(args.rust_result.read_text())
    if len(rust_rows) != 1:
        raise ValueError("Expected exactly one Rust fixed-noise trace row")
    rust = rust_rows[0]
    accelerator = manifest["runtime"]["pi05"]["accelerators"]
    asset_checks = {
        "model_library": abi["library_sha256"]
        == manifest["files"]["runtime/lib/libpi05-model-libtorch.so"]["sha256"],
        "weights": abi["weights_sha256"]
        == manifest["files"]["model/weights.safetensors"]["sha256"],
        "vision_torchscript": abi["vision_sha256"]
        == manifest["files"]["vision/pi05-vision.ts"]["sha256"],
        "helper": (
            abi["vision_trt"]["helper_sha256"]
            == abi["prefix_trt"]["helper_sha256"]
            == manifest["files"][accelerator["vision_trt"]["helper"]]["sha256"]
        ),
        "vision_engine": abi["vision_trt"]["engine_sha256"]
        == manifest["files"][accelerator["vision_trt"]["engine"]]["sha256"],
        "prefix_layer_mask": abi["prefix_trt"]["layer_mask"]
        == accelerator["prefix_trt"]["layer_mask"],
        "prefix_engines": all(
            abi["prefix_trt"]["engines"][str(index)] == manifest["files"][role]["sha256"]
            for index, role in enumerate(accelerator["prefix_trt"]["engines"])
        ),
        "prepared_case": abi["case_files"][0]
        == {path.name: hash_file(path) for path in args.case.iterdir() if path.is_file()},
    }
    if not all(asset_checks.values()):
        raise ValueError(f"ABI/bundle asset identity differs: {asset_checks}")
    abi_outputs = np.load(args.abi_outputs).astype("<f4", copy=False)
    if abi_outputs.shape != (2, 320) or not np.array_equal(abi_outputs[0], abi_outputs[1]):
        raise ValueError("Direct ABI A-A repeat output differs")
    normalized_abi = abi_outputs[0]
    normalized_rust = np.asarray(rust["normalized_actions"], dtype="<f4")
    actions_rust = np.asarray(rust_result["actions"], dtype="<f4")
    norm = json.loads((args.bundle / manifest["runtime"]["pi05"]["norm_stats"]).read_text())
    action_stats = norm["norm_stats"]["actions"]
    action_range = [
        high - low + 1e-6 for low, high in zip(action_stats["q01"], action_stats["q99"])
    ]
    actions_abi = np.empty((10, 7), dtype="<f4")
    for row in range(10):
        for column in range(7):
            half = np.float32(
                (np.float32(normalized_abi[row * 32 + column]) + np.float32(1.0)) / np.float32(2.0)
            )
            actions_abi[row, column] = np.float32(
                float(half) * action_range[column] + action_stats["q01"][column]
            )
    normalized_error = errors(normalized_rust, normalized_abi)
    action_error = errors(actions_rust, actions_abi)
    normalized_equal = normalized_error["float32_mismatches"] == 0
    final_equal = action_error["float32_mismatches"] == 0
    noise_sha256 = hash_file(args.noise)
    request_sha256 = hash_file(args.request)
    identities_ok = (
        rust.get("bundle_sha256") == bundle_sha256
        and rust.get("noise_mode") == "fixed"
        and rust.get("noise_sha256") == noise_sha256
        and rust_result.get("bundle_sha256") == bundle_sha256
        and rust_result.get("diagnostic_noise_sha256") == noise_sha256
    )
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-exact-assets-native-abi-vs-rust-runtime-fixed-noise",
        "passed": bool(normalized_equal and final_equal and identities_ok),
        "normalized_320_bitwise_equal": normalized_equal,
        "final_70_bitwise_equal": final_equal,
        "bundle_sha256": bundle_sha256,
        "request_sha256": request_sha256,
        "noise_sha256": noise_sha256,
        "asset_identity": asset_checks,
        "runtime_identity_passed": identities_ok,
        "normalized_errors": normalized_error,
        "final_errors": action_error,
        "normalized_abi_sha256": hashlib.sha256(normalized_abi.tobytes()).hexdigest(),
        "normalized_rust_sha256": hashlib.sha256(normalized_rust.tobytes()).hexdigest(),
        "final_abi_sha256": hashlib.sha256(actions_abi.tobytes()).hexdigest(),
        "final_rust_sha256": hashlib.sha256(actions_rust.tobytes()).hexdigest(),
        "abi_result_sha256": hash_file(args.abi_result),
        "abi_outputs_sha256": hash_file(args.abi_outputs),
        "rust_trace_sha256": hash_file(args.rust_trace),
        "rust_result_sha256": hash_file(args.rust_result),
        "accepted_error_threshold": None,
        "quality_claim": False,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
