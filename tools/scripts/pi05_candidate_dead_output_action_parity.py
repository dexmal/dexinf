"""Compare complete candidate actions after eliminating dead prefix outputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.client import _encode_image
from tools.scripts.pi05_prefix_dead_output_parity import _load_stack
from dexinf.artifacts import hash_file as sha256
import tools.scripts.pi05_candidate_native_server as candidate_module


def _request(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            "schema_version": 1,
            "instruction": str(data["prompt"]),
            "images": {
                "agentview_image": _encode_image(data["base_image"]),
                "robot0_eye_in_hand_image": _encode_image(data["wrist_image"]),
            },
            "state": data["state"].tolist(),
        }


def _actions(
    bundle: Path,
    native: Path,
    stack_type,
    requests: list[dict],
    noise: Path,
    device: str,
    *,
    prefix_execution: str = "auto",
) -> list[np.ndarray]:
    import torch

    original = candidate_module.NativePrefixStack
    candidate_module.NativePrefixStack = stack_type
    backend = None
    try:
        backend = candidate_module.Pi05CandidateNative(
            bundle / "model",
            bundle / "vision/pi05-vision.ts",
            bundle / "vision/report.json",
            native,
            device=device,
            noise_path=noise,
            prefix_execution=prefix_execution,
        )
        return [
            np.asarray(backend.infer(request)["actions"], dtype=np.float32) for request in requests
        ]
    finally:
        if backend is not None:
            backend.close()
        candidate_module.NativePrefixStack = original
        del backend
        gc.collect()
        torch.cuda.empty_cache()


def validate(
    bundle: Path,
    observation_a: Path,
    observation_b: Path,
    noise: Path,
    old_source: Path,
    new_source: Path,
    old_native: Path,
    new_native: Path,
    out: Path,
    *,
    device: str,
) -> dict:
    requests = [_request(observation_a), _request(observation_b), _request(observation_a)]
    old_type = _load_stack(old_source, "pi05_old_action_prefix")
    new_type = _load_stack(new_source, "pi05_new_action_prefix")
    old = _actions(bundle, old_native, old_type, requests, noise, device)
    new = _actions(bundle, new_native, new_type, requests, noise, device)
    checks = []
    for index, (a, b) in enumerate(zip(old, new, strict=True)):
        if a.shape != (10, 7) or b.shape != a.shape:
            raise AssertionError("PI0.5 candidate action geometry differs")
        unequal = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
        checks.append(
            {
                "request": index,
                "old_action_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                "new_action_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
                "unequal_float32": unequal,
            }
        )
        if unequal:
            raise AssertionError(f"PI0.5 candidate action differs at {index}")
    if not np.array_equal(old[0].view(np.uint32), old[2].view(np.uint32)) or not np.array_equal(
        new[0].view(np.uint32), new[2].view(np.uint32)
    ):
        raise AssertionError("PI0.5 candidate A→B→A repeat differs")
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-candidate-unused-prefix-output-full-action-parity",
        "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
        "observation_a_sha256": sha256(observation_a),
        "observation_b_sha256": sha256(observation_b),
        "noise_sha256": sha256(noise),
        "old_source_sha256": sha256(old_source),
        "new_source_sha256": sha256(new_source),
        "old_libraries": {
            name: sha256(old_native / f"libpi05-prefix-{name}.so")
            for name in ("attention-output", "mlp")
        },
        "new_libraries": {
            name: sha256(new_native / f"libpi05-prefix-{name}.so")
            for name in ("attention-output", "mlp")
        },
        "script_sha256": sha256(Path(__file__).resolve()),
        "device": device,
        "requests": checks,
        "all_actions_bitwise_equal": True,
        "reference_jax_parity_claim": False,
        "closed_loop_quality_claim": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in (
        "bundle",
        "observation-a",
        "observation-b",
        "noise",
        "old-source",
        "new-source",
        "old-native",
        "new-native",
        "out",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = validate(
        args.bundle,
        args.observation_a,
        args.observation_b,
        args.noise,
        args.old_source,
        args.new_source,
        args.old_native,
        args.new_native,
        args.out,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "requests": len(result["requests"]),
                "all_actions_bitwise_equal": result["all_actions_bitwise_equal"],
            },
            indent=2,
        )
    )
